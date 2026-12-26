#include "minicomm/p2p.cuh"
#include "minicomm/resources.hpp"

#include <cuda_runtime.h>
#include <sys/wait.h>
#include <unistd.h>

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>

namespace {

constexpr int kPayloadWords = 16;  // 128B payload
constexpr int kOrderingRounds = 1000;
constexpr int kWarmupRounds = 200;
constexpr int kBenchRounds = 10000;
constexpr std::uint64_t kTimeoutNs = 5000000000ULL;  // 5s GPU watchdog

__device__ __forceinline__ std::uint64_t payload_word(int dir, std::uint64_t seq, int idx) {
  return (static_cast<std::uint64_t>(dir) << 60) ^ (seq * 0x9E3779B97F4A7C15ULL) ^
         (static_cast<std::uint64_t>(idx) * 0xBF58476D1CE4E5B9ULL);
}

// Single-thread persistent kernel:
//   Phase 1: 1000 bidirectional ping-pong rounds with 128B payload before signal_sys, verifying
//            all 16 words after wait_sys before replying (guarantees release/acquire ordering).
//   Phase 2: 200 warmup + 10000 pure 0B signal ping-pong rounds timed by %globaltimer on rank 0.
__global__ void p2p_signal_test_and_bench_kernel(minicomm::PeerBufferView ctrl,
                                                 minicomm::PeerBufferView data,
                                                 int* out_errors,
                                                 std::uint64_t* out_bench_ns) {
  if (blockIdx.x != 0 || threadIdx.x != 0) return;

  const int rank = ctrl.rank;
  const int peer = 1 - rank;
  auto* my_sig = &static_cast<minicomm::SignalSlot*>(ctrl.ptrs[rank])->value;
  auto* peer_sig = &static_cast<minicomm::SignalSlot*>(ctrl.ptrs[peer])->value;
  auto* my_data = static_cast<std::uint64_t*>(data.ptrs[rank]);
  auto* peer_data = static_cast<std::uint64_t*>(data.ptrs[peer]);

  int errors = 0;
  std::uint64_t seq = 0;

  // Phase 1: Ordering correctness (128B payload + release/acquire ping-pong)
  for (int r = 0; r < kOrderingRounds; ++r) {
    ++seq;
    if (rank == 0) {
      for (int i = 0; i < kPayloadWords; ++i) peer_data[i] = payload_word(0, seq, i);
      minicomm::signal_sys(peer_sig, seq);

      minicomm::wait_sys(my_sig, seq, kTimeoutNs);
      for (int i = 0; i < kPayloadWords; ++i) {
        if (my_data[i] != payload_word(1, seq, i)) ++errors;
      }
    } else {
      minicomm::wait_sys(my_sig, seq, kTimeoutNs);
      for (int i = 0; i < kPayloadWords; ++i) {
        if (my_data[i] != payload_word(0, seq, i)) ++errors;
      }
      for (int i = 0; i < kPayloadWords; ++i) peer_data[i] = payload_word(1, seq, i);
      minicomm::signal_sys(peer_sig, seq);
    }
  }

  // Phase 2: Pure 0B signal ping-pong latency (warmup + timed)
  for (int r = 0; r < kWarmupRounds; ++r) {
    ++seq;
    if (rank == 0) {
      minicomm::signal_sys(peer_sig, seq);
      minicomm::wait_sys(my_sig, seq, kTimeoutNs);
    } else {
      minicomm::wait_sys(my_sig, seq, kTimeoutNs);
      minicomm::signal_sys(peer_sig, seq);
    }
  }

  const std::uint64_t t0 = minicomm::globaltimer_ns();
  for (int r = 0; r < kBenchRounds; ++r) {
    ++seq;
    if (rank == 0) {
      minicomm::signal_sys(peer_sig, seq);
      minicomm::wait_sys(my_sig, seq, kTimeoutNs);
    } else {
      minicomm::wait_sys(my_sig, seq, kTimeoutNs);
      minicomm::signal_sys(peer_sig, seq);
    }
  }
  const std::uint64_t t1 = minicomm::globaltimer_ns();

  *out_errors = errors;
  if (rank == 0) *out_bench_ns = (t1 - t0);
}

void run_rank(int rank, const std::string& uds_path) {
  minicomm::ResourceConfig cfg{};
  cfg.rank = rank;
  cfg.world_size = 2;
  cfg.device_id = rank;
  cfg.uds_path = uds_path;
  cfg.timeout_ms = 10000;

  minicomm::CommResources res;
  res.init(cfg);
  const int ctrl_id = res.alloc_buffer(sizeof(minicomm::SignalSlot));
  const int data_id = res.alloc_buffer(kPayloadWords * sizeof(std::uint64_t));
  const minicomm::PeerBufferView ctrl_v = res.buffer_view(ctrl_id);
  const minicomm::PeerBufferView data_v = res.buffer_view(data_id);

  cudaStream_t stream = nullptr;
  int* d_errors = nullptr;
  std::uint64_t* d_bench_ns = nullptr;
  if (cudaStreamCreate(&stream) != cudaSuccess ||
      cudaMalloc(&d_errors, sizeof(int)) != cudaSuccess ||
      cudaMalloc(&d_bench_ns, sizeof(std::uint64_t)) != cudaSuccess ||
      cudaMemsetAsync(d_errors, 0xFF, sizeof(int), stream) != cudaSuccess ||
      cudaMemsetAsync(d_bench_ns, 0, sizeof(std::uint64_t), stream) != cudaSuccess ||
      cudaStreamSynchronize(stream) != cudaSuccess) {
    std::exit(2);
  }

  // Freeze runtime strictly before launching the steady-state P2P kernel.
  res.freeze();
  const minicomm::WrapStats before = minicomm::wrap_stats();
  if (!res.is_frozen() || !minicomm::is_runtime_frozen()) std::exit(3);

  p2p_signal_test_and_bench_kernel<<<1, 1, 0, stream>>>(ctrl_v, data_v, d_errors, d_bench_ns);
  const cudaError_t launch_err = cudaGetLastError();
  const minicomm::WrapStats after = minicomm::wrap_stats();

  // Unfreeze only for host sync & result readback.
  minicomm::reset_runtime_freeze_for_test();
  if (launch_err != cudaSuccess || std::memcmp(&before, &after, sizeof(before)) != 0) {
    std::fprintf(stderr, "rank %d: frozen launch failed or wrap_stats changed\n", rank);
    std::exit(4);
  }
  if (cudaStreamSynchronize(stream) != cudaSuccess) std::exit(5);

  int h_errors = -1;
  std::uint64_t h_bench_ns = 0;
  std::uint64_t h_final_sig = 0;
  if (cudaMemcpy(&h_errors, d_errors, sizeof(int), cudaMemcpyDeviceToHost) != cudaSuccess ||
      cudaMemcpy(&h_bench_ns, d_bench_ns, sizeof(std::uint64_t), cudaMemcpyDeviceToHost) !=
          cudaSuccess ||
      cudaMemcpy(&h_final_sig, ctrl_v.ptrs[rank], sizeof(std::uint64_t), cudaMemcpyDeviceToHost) !=
          cudaSuccess) {
    std::exit(6);
  }

  cudaFree(d_bench_ns);
  cudaFree(d_errors);
  cudaStreamDestroy(stream);
  res.destroy();

  constexpr std::uint64_t kExpectedFinalSeq =
      static_cast<std::uint64_t>(kOrderingRounds + kWarmupRounds + kBenchRounds);
  if (h_errors != 0 || h_final_sig != kExpectedFinalSeq || (rank == 0 && h_bench_ns == 0)) {
    std::fprintf(stderr, "rank %d: verify failed (errors=%d, final_sig=%llu/%llu, bench_ns=%llu)\n",
                 rank, h_errors, static_cast<unsigned long long>(h_final_sig),
                 static_cast<unsigned long long>(kExpectedFinalSeq),
                 static_cast<unsigned long long>(h_bench_ns));
    std::exit(7);
  }

  if (rank == 0) {
    const double half_rtt_us =
        static_cast<double>(h_bench_ns) / (2.0 * static_cast<double>(kBenchRounds) * 1000.0);
    std::printf(
        "[p2p_signal] PASS (ordering=%d rounds 0 errors, 0B signal half-RTT=%.3f us over %d "
        "rounds)\n",
        kOrderingRounds, half_rtt_us, kBenchRounds);
    std::fflush(stdout);
  }
  std::exit(0);
}

}  // namespace

int main() {
  const std::string uds_path =
      "/tmp/minicomm_p2p_sig_" + std::to_string(static_cast<long>(::getpid())) + ".sock";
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
      std::fprintf(stderr, "[p2p_signal] rank %d failed (status=0x%x)\n", r, st);
      ++fails;
    }
  }
  return fails == 0 ? 0 : 1;
}
