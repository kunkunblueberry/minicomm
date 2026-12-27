#include "minicomm/collective.cuh"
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

constexpr std::uint8_t kCanary = 0xA5u;
constexpr std::size_t kGuard = 1024;
constexpr std::uint64_t kTimeoutNs = 5000000000ULL;

__device__ __forceinline__ std::uint8_t pat_byte(int src, int dst, std::uint32_t salt,
                                                 std::size_t idx) {
  std::uint64_t x = (static_cast<std::uint64_t>(src) << 56) ^
                    (static_cast<std::uint64_t>(dst) << 48) ^
                    (static_cast<std::uint64_t>(salt) * 0x9E3779B97F4A7C15ULL) ^
                    static_cast<std::uint64_t>(idx);
  x ^= x >> 33;
  x *= 0xFF51AFD7ED558CCDULL;
  x ^= x >> 33;
  const std::uint8_t v = static_cast<std::uint8_t>(x & 0xFFu);
  return (v == kCanary) ? static_cast<std::uint8_t>(v ^ 0x01u) : v;
}

__global__ void fill_src_kernel(std::uint8_t* src, int me, int ws, std::size_t peer_bytes,
                                std::uint32_t salt) {
  const std::size_t total = static_cast<std::size_t>(ws) * peer_bytes;
  const std::size_t tid = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  const std::size_t stride = static_cast<std::size_t>(gridDim.x) * blockDim.x;
  for (std::size_t i = tid; i < total; i += stride) {
    src[i] = pat_byte(me, static_cast<int>(i / peer_bytes), salt, i % peer_bytes);
  }
}

__global__ void fill_canary_kernel(std::uint8_t* dst, std::size_t bytes) {
  const std::size_t tid = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  const std::size_t stride = static_cast<std::size_t>(gridDim.x) * blockDim.x;
  for (std::size_t i = tid; i < bytes; i += stride) dst[i] = kCanary;
}

__global__ void verify_dst_kernel(const std::uint8_t* buf, std::size_t total_window,
                                  std::size_t base_off, int me, int ws, std::size_t peer_bytes,
                                  std::uint32_t salt, int* out_errors) {
  const std::size_t payload_total = static_cast<std::size_t>(ws) * peer_bytes;
  const std::size_t tid = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  const std::size_t stride = static_cast<std::size_t>(gridDim.x) * blockDim.x;
  int local_err = 0;
  for (std::size_t i = tid; i < total_window; i += stride) {
    std::uint8_t expected = kCanary;
    if (i >= base_off && i < base_off + payload_total) {
      const std::size_t rel = i - base_off;
      expected = pat_byte(static_cast<int>(rel / peer_bytes), me, salt, rel % peer_bytes);
    }
    if (buf[i] != expected) ++local_err;
  }
  if (local_err > 0) atomicAdd(out_errors, local_err);
}

void run_rank(int rank, int world_size, const std::string& uds_path) {
  minicomm::CommResources res;
  res.init(minicomm::ResourceConfig{rank, world_size, rank, uds_path, 15000});

  const std::size_t max_peer_bytes = 512u << 10;  // 512 KiB/peer (covers fused <=128KiB & 3-kernel >128KiB)
  const std::size_t src_cap = static_cast<std::size_t>(world_size) * max_peer_bytes;
  const std::size_t dst_cap = src_cap + 2 * kGuard;

  cudaStream_t stream = nullptr;
  std::uint8_t* d_dst = nullptr;
  int* d_errors = nullptr;
  if (cudaStreamCreate(&stream) != cudaSuccess || cudaMalloc(&d_dst, dst_cap) != cudaSuccess ||
      cudaMalloc(&d_errors, sizeof(int)) != cudaSuccess) {
    std::exit(2);
  }

  const int src_id = res.alloc_buffer(src_cap);
  const int ctrl_id = res.alloc_buffer(sizeof(minicomm::ChannelCtrl));
  const int ctrl1_id = res.alloc_buffer(sizeof(minicomm::ChannelCtrl));
  const auto g = res.group();
  const auto src_mem = res.buffer_mem(src_id);
  const auto ctrl = minicomm::make_peer_ctrl(g, res.buffer_mem(ctrl_id), 2);
  const auto ctrl_d1 = minicomm::make_peer_ctrl(g, res.buffer_mem(ctrl1_id), 1);
  auto* d_src = static_cast<std::uint8_t*>(src_mem.ptrs[rank]);

  struct Case {
    std::size_t peer_bytes;
    std::uint32_t salt;
  };
  const Case cases[] = {
      {0, 1},
      {13, 2},       // fused unaligned small
      {4096, 3},     // fused 4 KiB
      {8191, 4},     // fused boundary - 1 (unaligned tail)
      {8192, 5},     // fused exact upper boundary (8 KiB)
      {8193, 6},     // 3-kernel boundary + 1 (unaligned tail)
      {524288, 7},   // 3-kernel 512 KiB
  };

  for (const Case& c : cases) {
    const std::size_t payload_total = static_cast<std::size_t>(world_size) * c.peer_bytes;
    const std::size_t window = payload_total + 2 * kGuard;
    if (cudaMemsetAsync(d_dst, kCanary, window, stream) != cudaSuccess ||
        cudaMemsetAsync(d_errors, 0, sizeof(int), stream) != cudaSuccess) {
      std::exit(3);
    }
    if (c.peer_bytes > 0) {
      fill_src_kernel<<<32, 256, 0, stream>>>(d_src, rank, world_size, c.peer_bytes, c.salt);
    }
    const int budget = (c.peer_bytes == 524288) ? 24 : 96;
    minicomm::launch_all_to_all_direct(g, ctrl, src_mem, d_dst + kGuard, c.peer_bytes, stream,
                                       kTimeoutNs, budget);
    verify_dst_kernel<<<32, 256, 0, stream>>>(d_dst, window, kGuard, rank, world_size, c.peer_bytes,
                                              c.salt, d_errors);
    int h_err = -1;
    if (cudaGetLastError() != cudaSuccess || cudaStreamSynchronize(stream) != cudaSuccess ||
        cudaMemcpy(&h_err, d_errors, sizeof(int), cudaMemcpyDeviceToHost) != cudaSuccess ||
        h_err != 0) {
      std::fprintf(stderr, "[direct_a2a] W=%d rank=%d FAIL peer_bytes=%zu errs=%d\n", world_size,
                   rank, c.peer_bytes, h_err);
      std::exit(4);
    }
  }

  // Frozen CUDA Graph replay covering BOTH fused (4 KiB) and 3-kernel (256 KiB) with per-op verify!
  if (cudaMemsetAsync(d_errors, 0, sizeof(int), stream) != cudaSuccess ||
      cudaStreamSynchronize(stream) != cudaSuccess) {
    std::exit(5);
  }
  cudaGraph_t graph = nullptr;
  cudaGraphExec_t graph_exec = nullptr;
  if (cudaStreamBeginCapture(stream, cudaStreamCaptureModeGlobal) != cudaSuccess) std::exit(5);
  fill_src_kernel<<<16, 256, 0, stream>>>(d_src, rank, world_size, 4096, 50u);
  minicomm::launch_all_to_all_direct(g, ctrl, src_mem, d_dst + kGuard, 4096, stream, kTimeoutNs);
  verify_dst_kernel<<<16, 256, 0, stream>>>(d_dst + kGuard,
                                            static_cast<std::size_t>(world_size) * 4096, 0, rank,
                                            world_size, 4096, 50u, d_errors);
  fill_canary_kernel<<<32, 256, 0, stream>>>(d_dst + kGuard,
                                             static_cast<std::size_t>(world_size) * 262144);
  fill_src_kernel<<<32, 256, 0, stream>>>(d_src, rank, world_size, 262144, 51u);
  minicomm::launch_all_to_all_direct(g, ctrl, src_mem, d_dst + kGuard, 262144, stream, kTimeoutNs);
  verify_dst_kernel<<<32, 256, 0, stream>>>(d_dst + kGuard,
                                            static_cast<std::size_t>(world_size) * 262144, 0, rank,
                                            world_size, 262144, 51u, d_errors);
  if (cudaStreamEndCapture(stream, &graph) != cudaSuccess ||
      cudaGraphInstantiate(&graph_exec, graph, nullptr, nullptr, 0) != cudaSuccess) {
    std::exit(5);
  }

  res.freeze();
  const minicomm::WrapStats wb = minicomm::wrap_stats();
  for (int i = 0; i < 50; ++i) {
    if (cudaGraphLaunch(graph_exec, stream) != cudaSuccess) std::exit(6);
  }
  const minicomm::WrapStats wa = minicomm::wrap_stats();
  minicomm::reset_runtime_freeze_for_test();
  int g_err = -1;
  if (std::memcmp(&wb, &wa, sizeof(wb)) != 0 || cudaStreamSynchronize(stream) != cudaSuccess ||
      cudaMemcpy(&g_err, d_errors, sizeof(int), cudaMemcpyDeviceToHost) != cudaSuccess ||
      g_err != 0) {
    std::fprintf(stderr, "[direct_a2a] W=%d rank=%d Graph FAIL errs=%d\n", world_size, rank, g_err);
    std::exit(6);
  }
  // Regression for depth=1 on BOTH fused (e=1,2) and 3-kernel (e=3,4) Direct Pull paths:
  // both paths hit an even epoch so slot 1 must remain 0 after 4 rounds.
  const std::size_t d1_sizes[4] = {4096u, 4096u, 16384u, 16384u};
  for (std::size_t pb : d1_sizes) {
    minicomm::launch_all_to_all_direct(g, ctrl_d1, src_mem, d_dst + kGuard, pb, stream,
                                       5000000000ULL, 96);
  }
  if (cudaStreamSynchronize(stream) != cudaSuccess) std::exit(8);
  minicomm::ChannelCtrl h_d1{};
  if (cudaMemcpy(&h_d1, ctrl_d1.ptrs[rank], sizeof(h_d1), cudaMemcpyDeviceToHost) != cudaSuccess) {
    std::exit(8);
  }
  if (h_d1.gpu_seq.value != 4ULL) std::exit(9);
  for (int p = 0; p < world_size; ++p) {
    if (p != rank && (h_d1.ready[0][p].value != 4ULL || h_d1.ack[0][p].value != 4ULL ||
                      h_d1.ready[1][p].value != 0ULL || h_d1.ack[1][p].value != 0ULL)) {
      std::exit(9);
    }
  }

  cudaGraphExecDestroy(graph_exec);
  cudaGraphDestroy(graph);

  if (rank == 0) {
    std::printf(
        "[direct_a2a] PASS (W=%d, 7 fused/3-kernel boundary cases + 50x frozen mixed Graph 0 "
        "errors, wrap +0)\n",
        world_size);
    std::fflush(stdout);
  }

  cudaFree(d_errors);
  cudaFree(d_dst);
  cudaStreamDestroy(stream);
  res.destroy();
  std::exit(0);
}

int run_world(int world_size) {
  const std::string uds_path = "/tmp/minicomm_direct_a2a_" +
                               std::to_string(static_cast<long>(::getpid())) + "_w" +
                               std::to_string(world_size) + ".sock";
  pid_t pids[minicomm::kMaxRanks]{};
  for (int r = 0; r < world_size; ++r) {
    const pid_t pid = ::fork();
    if (pid < 0) return 1;
    if (pid == 0) run_rank(r, world_size, uds_path);
    pids[r] = pid;
  }
  int fails = 0;
  for (int r = 0; r < world_size; ++r) {
    int st = 0;
    if (::waitpid(pids[r], &st, 0) < 0 || !WIFEXITED(st) || WEXITSTATUS(st) != 0) {
      std::fprintf(stderr, "[direct_a2a] W=%d rank %d failed (status=0x%x)\n", world_size, r, st);
      ++fails;
    }
  }
  return fails;
}

// Death test: forbid dst overlap with either `ch.src.ptrs[me]` or `ch.ctrl.ptrs[me]`.
int run_overlap_death_test(bool overlap_ctrl) {
  const pid_t pid = ::fork();
  if (pid < 0) return 1;
  if (pid == 0) {
    const std::string uds = "/tmp/minicomm_direct_ovl_" +
                            std::to_string(static_cast<long>(::getpid())) +
                            (overlap_ctrl ? "_ctrl.sock" : "_src.sock");
    minicomm::CommResources res;
    res.init(minicomm::ResourceConfig{0, 1, 0, uds, 5000});
    const int sid = res.alloc_buffer(4096);
    const int cid = res.alloc_buffer(sizeof(minicomm::ChannelCtrl));
    const auto g = res.group();
    const auto src_mem = res.buffer_mem(sid);
    const auto ctrl = minicomm::make_peer_ctrl(g, res.buffer_mem(cid));
    void* bad_dst = overlap_ctrl ? static_cast<void*>(ctrl.ptrs[0]) : src_mem.ptrs[0];
    minicomm::launch_all_to_all_direct(g, ctrl, src_mem, bad_dst, 8, nullptr, kTimeoutNs);
    std::exit(0);
  }
  int st = 0;
  if (::waitpid(pid, &st, 0) < 0 || !WIFSIGNALED(st) || WTERMSIG(st) != SIGABRT) {
    std::fprintf(stderr, "[direct_a2a] overlap(%s) death test failed (status=0x%x)\n",
                 overlap_ctrl ? "ctrl" : "src", st);
    return 1;
  }
  std::printf("[direct_a2a] PASS (%s overlap death test SIGABRT)\n",
              overlap_ctrl ? "ctrl" : "src");
  std::fflush(stdout);
  return 0;
}

}  // namespace

int main(int argc, char** argv) {
  int max_w = 2;
  bool run_abort_tests = true;
  for (int i = 1; i < argc; ++i) {
    if (std::strcmp(argv[i], "--no-abort-tests") == 0) {
      run_abort_tests = false;
    } else {
      max_w = std::atoi(argv[i]);
    }
  }
  int fails = 0;
  if (run_abort_tests) {
    fails += run_overlap_death_test(false);
    fails += run_overlap_death_test(true);
  }
  fails += run_world(1);
  if (max_w >= 2) fails += run_world(2);
  if (max_w >= 4) fails += run_world(4);
  if (max_w >= 8) fails += run_world(8);
  return fails == 0 ? 0 : 1;
}
