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

constexpr std::size_t kPeerBytes = 65536;  // 64 KiB per peer (multi-CTA uint4)
constexpr std::size_t kPeerWords = kPeerBytes / sizeof(std::uint64_t);
constexpr int kGraphReplays = 1000;
constexpr std::uint64_t kTimeoutNs = 5000000000ULL;

__device__ __forceinline__ std::uint64_t graph_word(int src, int dst, std::uint64_t epoch,
                                                    std::size_t idx) {
  std::uint64_t x = (static_cast<std::uint64_t>(src) << 56) ^
                    (static_cast<std::uint64_t>(dst) << 48) ^ (epoch * 0x9E3779B97F4A7C15ULL) ^
                    (static_cast<std::uint64_t>(idx) * 0xBF58476D1CE4E5B9ULL);
  x ^= x >> 30;
  x *= 0xBF58476D1CE4E5B9ULL;
  return x ^ (x >> 27);
}

// Runs BEFORE launch_simple_exchange inside the captured Graph: reads `gpu_seq + 1` so every
// Graph replay generates fresh, unique per-round data across all (src, dst, idx).
__global__ void gen_input_kernel(minicomm::ChannelView ch, std::uint64_t* local_src,
                                 std::size_t peer_words) {
  const std::uint64_t epoch = minicomm::channel_current_epoch(ch);
  const int me = ch.data.rank;
  const int ws = ch.data.world_size;
  const std::size_t tid = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  const std::size_t stride = static_cast<std::size_t>(gridDim.x) * blockDim.x;
  const std::size_t total = static_cast<std::size_t>(ws) * peer_words;
  for (std::size_t i = tid; i < total; i += stride) {
    const int dst = static_cast<int>(i / peer_words);
    const std::size_t idx = i % peer_words;
    local_src[i] = graph_word(me, dst, epoch, idx);
  }
}

// Runs AFTER launch_simple_exchange inside the captured Graph: `gpu_seq` has just advanced to
// `epoch`, so verify all `ws` slices (including self) and accumulate errors across all replays.
__global__ void verify_output_kernel(minicomm::ChannelView ch, const std::uint64_t* local_dst,
                                     std::size_t peer_words, int* acc_errors) {
  const std::uint64_t epoch = minicomm::channel_ctrl_ptr(ch, ch.ctrl.rank)->gpu_seq.value;
  const int me = ch.data.rank;
  const int ws = ch.data.world_size;
  const std::size_t tid = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  const std::size_t stride = static_cast<std::size_t>(gridDim.x) * blockDim.x;
  const std::size_t total = static_cast<std::size_t>(ws) * peer_words;
  int local_err = 0;
  for (std::size_t i = tid; i < total; i += stride) {
    const int src = static_cast<int>(i / peer_words);
    const std::size_t idx = i % peer_words;
    if (local_dst[i] != graph_word(src, me, epoch, idx)) ++local_err;
  }
  if (local_err > 0) atomicAdd(acc_errors, local_err);
}

void run_rank(int rank, int world_size, const std::string& uds_path, int replays) {
  minicomm::ResourceConfig cfg{rank, world_size, rank, uds_path, 10000};
  minicomm::CommResources res;
  res.init(cfg);

  const int data_id = res.alloc_buffer(2 * static_cast<std::size_t>(world_size) * kPeerBytes);
  const int ctrl_id = res.alloc_buffer(sizeof(minicomm::ChannelCtrl));
  const minicomm::ChannelView ch =
      minicomm::make_channel_view(res.buffer_view(data_id), res.buffer_view(ctrl_id), kPeerBytes,
                                  /*depth=*/2);

  cudaStream_t stream = nullptr;
  std::uint64_t* d_src = nullptr;
  std::uint64_t* d_dst = nullptr;
  int* d_errors = nullptr;
  const std::size_t io_bytes = static_cast<std::size_t>(world_size) * kPeerBytes;
  if (cudaStreamCreate(&stream) != cudaSuccess || cudaMalloc(&d_src, io_bytes) != cudaSuccess ||
      cudaMalloc(&d_dst, io_bytes) != cudaSuccess ||
      cudaMalloc(&d_errors, sizeof(int)) != cudaSuccess ||
      cudaMemsetAsync(d_errors, 0, sizeof(int), stream) != cudaSuccess ||
      cudaStreamSynchronize(stream) != cudaSuccess) {
    std::exit(2);
  }

  // 1. Verify 0-byte sync exchange before Graph capture (increments gpu_seq by 1).
  minicomm::launch_simple_exchange(ch, d_src, d_dst, 0, stream, kTimeoutNs);
  if (cudaGetLastError() != cudaSuccess || cudaStreamSynchronize(stream) != cudaSuccess) {
    std::exit(3);
  }

  // 2. Capture full gen -> launch_simple_exchange -> verify step into a CUDA Graph.
  cudaGraph_t graph = nullptr;
  cudaGraphExec_t graph_exec = nullptr;
  if (cudaStreamBeginCapture(stream, cudaStreamCaptureModeGlobal) != cudaSuccess) std::exit(4);
  gen_input_kernel<<<16, 256, 0, stream>>>(ch, d_src, kPeerWords);
  minicomm::launch_simple_exchange(ch, d_src, d_dst, kPeerBytes, stream, kTimeoutNs, 8);
  verify_output_kernel<<<16, 256, 0, stream>>>(ch, d_dst, kPeerWords, d_errors);
  if (cudaStreamEndCapture(stream, &graph) != cudaSuccess ||
      cudaGraphInstantiate(&graph_exec, graph, nullptr, nullptr, 0) != cudaSuccess) {
    std::exit(5);
  }

  // 3. Freeze runtime and replay the captured Graph `replays` times with 0 alloc/sync/wrap calls.
  res.freeze();
  const minicomm::WrapStats wb = minicomm::wrap_stats();
  if (!res.is_frozen() || !minicomm::is_runtime_frozen()) std::exit(6);

  for (int i = 0; i < replays; ++i) {
    if (cudaGraphLaunch(graph_exec, stream) != cudaSuccess) std::exit(7);
  }
  const minicomm::WrapStats wa = minicomm::wrap_stats();

  minicomm::reset_runtime_freeze_for_test();
  if (std::memcmp(&wb, &wa, sizeof(wb)) != 0 || cudaStreamSynchronize(stream) != cudaSuccess) {
    std::fprintf(stderr, "[simple_graph] rank %d/%d frozen replay or sync failed\n", rank,
                 world_size);
    std::exit(8);
  }

  int h_err = -1;
  std::uint64_t h_seq = 0;
  if (cudaMemcpy(&h_err, d_errors, sizeof(int), cudaMemcpyDeviceToHost) != cudaSuccess ||
      cudaMemcpy(&h_seq, &static_cast<minicomm::ChannelCtrl*>(ch.ctrl.ptrs[rank])->gpu_seq.value,
                 sizeof(std::uint64_t), cudaMemcpyDeviceToHost) != cudaSuccess) {
    std::exit(9);
  }

  // Strictly destroy CUDA Graph BEFORE tearing down CommResources!
  cudaGraphExecDestroy(graph_exec);
  cudaGraphDestroy(graph);
  cudaFree(d_errors);
  cudaFree(d_dst);
  cudaFree(d_src);
  cudaStreamDestroy(stream);
  res.destroy();

  const std::uint64_t expected_seq = static_cast<std::uint64_t>(replays + 1);
  if (h_err != 0 || h_seq != expected_seq) {
    std::fprintf(stderr, "[simple_graph] rank %d/%d FAIL errs=%d seq=%llu/%llu\n", rank,
                 world_size, h_err, static_cast<unsigned long long>(h_seq),
                 static_cast<unsigned long long>(expected_seq));
    std::exit(10);
  }

  if (rank == 0) {
    std::printf(
        "[simple_graph] PASS (W=%d, 0B sync + %d frozen Graph replays 0 errors, seq=%llu, "
        "wrap_stats=+0)\n",
        world_size, replays, static_cast<unsigned long long>(h_seq));
    std::fflush(stdout);
  }
  std::exit(0);
}

int run_world(int world_size, int replays) {
  const std::string uds_path = "/tmp/minicomm_sgraph_" + std::to_string(static_cast<long>(::getpid())) +
                               "_w" + std::to_string(world_size) + ".sock";
  pid_t pids[minicomm::kMaxRanks]{};
  for (int r = 0; r < world_size; ++r) {
    const pid_t pid = ::fork();
    if (pid < 0) return 1;
    if (pid == 0) run_rank(r, world_size, uds_path, replays);
    pids[r] = pid;
  }
  int fails = 0;
  for (int r = 0; r < world_size; ++r) {
    int st = 0;
    if (::waitpid(pids[r], &st, 0) < 0 || !WIFEXITED(st) || WEXITSTATUS(st) != 0) {
      std::fprintf(stderr, "[simple_graph] W=%d rank %d failed (status=0x%x)\n", world_size, r, st);
      ++fails;
    }
  }
  return fails;
}

}  // namespace

int main(int argc, char** argv) {
  int replays = kGraphReplays;
  for (int i = 1; i < argc; ++i) {
    if (std::strcmp(argv[i], "--fast") == 0) replays = 20;
  }
  int fails = 0;
  fails += run_world(1, replays);
  fails += run_world(2, replays);
  return fails == 0 ? 0 : 1;
}
