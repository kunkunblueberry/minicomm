#include "minicomm/channel.cuh"
#include "minicomm/resources.hpp"

#include <cuda_runtime.h>
#include <sys/wait.h>
#include <unistd.h>

#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>

namespace {

constexpr std::size_t kPayloadBytes = 4096;  // 512 uint64_t words per (slot, src)
constexpr std::size_t kPayloadWords = kPayloadBytes / sizeof(std::uint64_t);
constexpr std::uint64_t kTimeoutNs = 5000000000ULL;

__device__ __forceinline__ std::uint64_t round_word(int src, std::uint64_t epoch, std::size_t idx) {
  std::uint64_t x = (static_cast<std::uint64_t>(src) << 56) ^ (epoch * 0x9E3779B97F4A7C15ULL) ^
                    (static_cast<std::uint64_t>(idx) * 0xBF58476D1CE4E5B9ULL);
  x ^= x >> 30;
  x *= 0xBF58476D1CE4E5B9ULL;
  return x ^ (x >> 27);
}

__global__ void push_round_payload_kernel(minicomm::CommGroup g, minicomm::PeerCtrl ctrl,
                                          minicomm::PeerMem data, int depth) {
  const std::uint64_t e = minicomm::ctrl_current_epoch(g, ctrl);
  const int s = minicomm::ctrl_slot_index(e, depth);
  const int me = g.rank;
  const int peer = 1 - me;
  auto* dst = reinterpret_cast<std::uint64_t*>(
      minicomm::ring_slot_ptr(data, g.world_size, kPayloadBytes, peer, s, me));
  for (std::size_t i = threadIdx.x; i < kPayloadWords; i += blockDim.x) {
    dst[i] = round_word(me, e, i);
  }
}

__global__ void slow_consume_and_verify_kernel(minicomm::CommGroup g, minicomm::PeerCtrl ctrl,
                                               minicomm::PeerMem data, int depth,
                                               std::uint64_t delay_ns, int* out_errors) {
  const std::uint64_t e = minicomm::ctrl_current_epoch(g, ctrl);
  const int s = minicomm::ctrl_slot_index(e, depth);
  const int me = g.rank;
  const int peer = 1 - me;

  if (delay_ns > 0 && threadIdx.x == 0) {
    const std::uint64_t t0 = minicomm::globaltimer_ns();
    while (minicomm::globaltimer_ns() - t0 < delay_ns) {
    }
  }
  __syncthreads();

  const auto* rx = reinterpret_cast<const std::uint64_t*>(
      minicomm::ring_slot_ptr(data, g.world_size, kPayloadBytes, me, s, peer));
  int local_err = 0;
  for (std::size_t i = threadIdx.x; i < kPayloadWords; i += blockDim.x) {
    if (rx[i] != round_word(peer, e, i)) ++local_err;
  }
  if (local_err > 0) atomicAdd(out_errors, local_err);
}

__global__ void wait_specific_ready_kernel(minicomm::CommGroup g, minicomm::PeerCtrl ctrl,
                                           std::uint64_t target, std::uint64_t timeout_ns) {
  if (blockIdx.x != 0 || threadIdx.x != 0) return;
  const int me = g.rank;
  const int peer = 1 - me;
  minicomm::wait_sys(&ctrl.ptrs[me]->ready[0][peer].value, target, timeout_ns);
}

int run_depth1_mutation_case(minicomm::CommResources& res, int rank, bool enable_wait_ack,
                             cudaStream_t stream, int* d_errors) {
  const int data_id = res.alloc_buffer(2 * kPayloadBytes);  // depth=1 * world_size=2
  const int ctrl_id = res.alloc_buffer(sizeof(minicomm::ChannelCtrl));
  const auto g = res.group();
  const auto data = res.buffer_mem(data_id);
  const auto ctrl = minicomm::make_peer_ctrl(g, res.buffer_mem(ctrl_id));

  if (cudaMemsetAsync(d_errors, 0, sizeof(int), stream) != cudaSuccess ||
      cudaStreamSynchronize(stream) != cudaSuccess) {
    std::exit(3);
  }
  res.barrier();

  constexpr std::uint64_t kSlowDelayNs = 2000000ULL;
  for (int r = 0; r < 2; ++r) {
    if (rank == 0) {
      if (enable_wait_ack) {
        minicomm::channel_wait_ack_kernel<<<1, 32, 0, stream>>>(g, ctrl, 1, kTimeoutNs);
      }
      push_round_payload_kernel<<<1, 256, 0, stream>>>(g, ctrl, data, 1);
      minicomm::channel_publish_ready_kernel<<<1, 32, 0, stream>>>(g, ctrl, 1);
      minicomm::channel_advance_seq_kernel<<<1, 1, 0, stream>>>(g, ctrl);
    } else {
      if (!enable_wait_ack && r == 0) {
        wait_specific_ready_kernel<<<1, 1, 0, stream>>>(g, ctrl, 2ULL, kTimeoutNs);
      } else {
        minicomm::channel_wait_ready_kernel<<<1, 32, 0, stream>>>(g, ctrl, 1, kTimeoutNs);
      }
      slow_consume_and_verify_kernel<<<1, 256, 0, stream>>>(
          g, ctrl, data, 1, (enable_wait_ack && r == 0) ? kSlowDelayNs : 0, d_errors);
      minicomm::channel_send_ack_kernel<<<1, 32, 0, stream>>>(g, ctrl, 1);
      minicomm::channel_advance_seq_kernel<<<1, 1, 0, stream>>>(g, ctrl);
    }
  }

  int h_err = -1;
  if (cudaGetLastError() != cudaSuccess || cudaStreamSynchronize(stream) != cudaSuccess ||
      cudaMemcpy(&h_err, d_errors, sizeof(int), cudaMemcpyDeviceToHost) != cudaSuccess) {
    std::exit(4);
  }
  res.barrier();
  return h_err;
}

void run_rank(int rank, const std::string& uds_path) {
  minicomm::ResourceConfig cfg{rank, 2, rank, uds_path, 10000};
  minicomm::CommResources res;
  res.init(cfg);

  cudaStream_t stream = nullptr;
  int* d_errors = nullptr;
  if (cudaStreamCreate(&stream) != cudaSuccess || cudaMalloc(&d_errors, sizeof(int)) != cudaSuccess) {
    std::exit(2);
  }

  // 1. Deterministic depth=1 mutation red-check:
  //    - With wait_ack disabled: slow Rank 1 MUST observe round-1 overwrite corruption (errs > 0).
  //    - With wait_ack enabled:  slow Rank 1 MUST observe 0 errors.
  const int mut_errs = run_depth1_mutation_case(res, rank, /*enable_wait_ack=*/false, stream, d_errors);
  const int safe_errs = run_depth1_mutation_case(res, rank, /*enable_wait_ack=*/true, stream, d_errors);
  if (rank == 1 && (mut_errs == 0 || safe_errs != 0)) {
    std::fprintf(stderr, "[channel_reuse] depth=1 mutation check FAILED (mut_errs=%d, safe_errs=%d)\n",
                 mut_errs, safe_errs);
    std::exit(5);
  }

  // 2. Depth=2, 64-round zero-host-sync slow-reader stress under freeze_runtime().
  const int data_id = res.alloc_buffer(2 * 2 * kPayloadBytes);  // depth=2 * world_size=2
  const int ctrl_id = res.alloc_buffer(sizeof(minicomm::ChannelCtrl));
  const auto g = res.group();
  const auto data = res.buffer_mem(data_id);
  const auto ctrl = minicomm::make_peer_ctrl(g, res.buffer_mem(ctrl_id));

  if (cudaMemsetAsync(d_errors, 0, sizeof(int), stream) != cudaSuccess ||
      cudaStreamSynchronize(stream) != cudaSuccess) {
    std::exit(3);
  }

  constexpr int kRounds = 64;
  constexpr std::uint64_t kReaderDelayNs = 150000ULL;  // 150 us delay on rank 1 each round

  res.freeze();
  const minicomm::WrapStats wb = minicomm::wrap_stats();
  if (!res.is_frozen() || !minicomm::is_runtime_frozen()) std::exit(6);

  for (int r = 0; r < kRounds; ++r) {
    minicomm::channel_wait_ack_kernel<<<1, 32, 0, stream>>>(g, ctrl, 2, kTimeoutNs);
    push_round_payload_kernel<<<1, 256, 0, stream>>>(g, ctrl, data, 2);
    minicomm::channel_publish_ready_kernel<<<1, 32, 0, stream>>>(g, ctrl, 2);
    minicomm::channel_wait_ready_kernel<<<1, 32, 0, stream>>>(g, ctrl, 2, kTimeoutNs);
    slow_consume_and_verify_kernel<<<1, 256, 0, stream>>>(
        g, ctrl, data, 2, (rank == 1) ? kReaderDelayNs : 0, d_errors);
    minicomm::channel_send_ack_kernel<<<1, 32, 0, stream>>>(g, ctrl, 2);
    minicomm::channel_advance_seq_kernel<<<1, 1, 0, stream>>>(g, ctrl);
  }
  const cudaError_t launch_err = cudaGetLastError();
  const minicomm::WrapStats wa = minicomm::wrap_stats();

  minicomm::reset_runtime_freeze_for_test();
  if (launch_err != cudaSuccess || std::memcmp(&wb, &wa, sizeof(wb)) != 0 ||
      cudaStreamSynchronize(stream) != cudaSuccess) {
    std::fprintf(stderr, "[channel_reuse] rank %d frozen launch/sync failed\n", rank);
    std::exit(7);
  }

  int h_err = -1;
  std::uint64_t h_seq = 0;
  if (cudaMemcpy(&h_err, d_errors, sizeof(int), cudaMemcpyDeviceToHost) != cudaSuccess ||
      cudaMemcpy(&h_seq, &ctrl.ptrs[rank]->gpu_seq.value, sizeof(std::uint64_t),
                 cudaMemcpyDeviceToHost) != cudaSuccess) {
    std::exit(8);
  }

  cudaFree(d_errors);
  cudaStreamDestroy(stream);
  res.destroy();

  if (h_err != 0 || h_seq != static_cast<std::uint64_t>(kRounds)) {
    std::fprintf(stderr, "[channel_reuse] rank %d FAIL errs=%d seq=%llu/%d\n", rank, h_err,
                 static_cast<unsigned long long>(h_seq), kRounds);
    std::exit(9);
  }

  if (rank == 1) {
    std::printf(
        "[channel_reuse] PASS (depth=1 mutation RED=%d errs -> WITH ack=0 errs; depth=2 %d "
        "slow-reader rounds 0 errors, seq=%llu, frozen wrap_stats=+0)\n",
        mut_errs, kRounds, static_cast<unsigned long long>(h_seq));
    std::fflush(stdout);
  }
  std::exit(0);
}

}  // namespace

int main() {
  const std::string uds_path =
      "/tmp/minicomm_ch_reuse_" + std::to_string(static_cast<long>(::getpid())) + ".sock";
  pid_t pids[2]{};
  for (int r = 0; r < 2; ++r) {
    const pid_t pid = ::fork();
    if (pid < 0) return 1;
    if (pid == 0) run_rank(r, uds_path);
    pids[r] = pid;
  }
  int fails = 0;
  for (int r = 0; r < 2; ++r) {
    int st = 0;
    if (::waitpid(pids[r], &st, 0) < 0 || !WIFEXITED(st) || WEXITSTATUS(st) != 0) {
      std::fprintf(stderr, "[channel_reuse] rank %d failed (status=0x%x)\n", r, st);
      ++fails;
    }
  }
  return fails == 0 ? 0 : 1;
}
