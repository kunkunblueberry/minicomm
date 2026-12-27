#include "minicomm/collective.cuh"
#include "minicomm/resources.hpp"

#include <cuda_runtime.h>
#include <sys/wait.h>
#include <unistd.h>

#include <chrono>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>

namespace {

constexpr std::uint8_t kCanary = 0xA5u;
constexpr std::size_t kGuard = 1024;
constexpr std::size_t kBenchPeerBytes = 16u << 20;  // 16 MiB per peer
constexpr std::uint64_t kTimeoutNs = 5000000000ULL;

__device__ __forceinline__ std::uint8_t a2a_byte(int src, int dst, std::uint32_t salt,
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

__global__ void fill_a2a_src_kernel(std::uint8_t* src, int me, int ws, std::size_t peer_bytes,
                                    std::uint32_t salt) {
  const std::size_t total = static_cast<std::size_t>(ws) * peer_bytes;
  const std::size_t tid = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  const std::size_t stride = static_cast<std::size_t>(gridDim.x) * blockDim.x;
  for (std::size_t i = tid; i < total; i += stride) {
    const int dst = static_cast<int>(i / peer_bytes);
    const std::size_t idx = i % peer_bytes;
    src[i] = a2a_byte(me, dst, salt, idx);
  }
}

__global__ void verify_a2a_dst_kernel(const std::uint8_t* buf, std::size_t total_window,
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
      const int src = static_cast<int>(rel / peer_bytes);
      const std::size_t idx = rel % peer_bytes;
      expected = a2a_byte(src, me, salt, idx);
    }
    if (buf[i] != expected) ++local_err;
  }
  if (local_err > 0) atomicAdd(out_errors, local_err);
}

void run_rank(int rank, int world_size, const std::string& uds_path, bool run_bench) {
  minicomm::ResourceConfig cfg{rank, world_size, rank, uds_path, 10000};
  minicomm::CommResources res;
  res.init(cfg);

  const std::size_t max_peer_bytes = run_bench ? kBenchPeerBytes : (256u << 10);
  const std::size_t ll_stride = minicomm::ll_buffer_bytes(minicomm::kAllToAllLlMaxBytes);
  const std::size_t ll_total_bytes = 2 * static_cast<std::size_t>(world_size) * ll_stride;

  cudaStream_t stream = nullptr;
  std::uint8_t* d_src = nullptr;
  std::uint8_t* d_dst = nullptr;
  void* ext_ll_raw = nullptr;
  int* d_errors = nullptr;
  const std::size_t io_cap = static_cast<std::size_t>(world_size) * max_peer_bytes + 2 * kGuard;
  if (cudaStreamCreate(&stream) != cudaSuccess || cudaMalloc(&d_src, io_cap) != cudaSuccess ||
      cudaMalloc(&d_dst, io_cap) != cudaSuccess ||
      cudaMalloc(&ext_ll_raw, ll_total_bytes) != cudaSuccess ||
      cudaMalloc(&d_errors, sizeof(int)) != cudaSuccess) {
    std::exit(2);
  }
  // Pre-poison externally registered LL buffer with stale `flag=1` bytes (0x01) to prove
  // make_collective_channel clears external LL buffers before round 1!
  if (cudaMemsetAsync(ext_ll_raw, 0x01, ll_total_bytes, stream) != cudaSuccess ||
      cudaMemsetAsync(d_src, 0x3C, io_cap, stream) != cudaSuccess ||
      cudaStreamSynchronize(stream) != cudaSuccess) {
    std::exit(2);
  }

  const int data_id =
      res.alloc_buffer(2 * static_cast<std::size_t>(world_size) * max_peer_bytes);
  const int ctrl_id = res.alloc_buffer(sizeof(minicomm::ChannelCtrl));
  const int ll_id = res.register_buffer(ext_ll_raw, ll_total_bytes);

  const auto g = res.group();
  const auto data = res.buffer_mem(data_id);
  const auto ctrl = minicomm::make_peer_ctrl(g, res.buffer_mem(ctrl_id));
  const auto ll_mem = res.buffer_mem(ll_id);
  minicomm::init_ll_buffer(res, ctrl, ll_mem, ll_stride, /*depth=*/2, stream, &data);

  // Explicitly assert EVERY byte of pre-poisoned external LL buffer was cleared to 0 before round 1!
  {
    auto* h_ll = static_cast<std::uint8_t*>(std::malloc(ll_total_bytes));
    if (!h_ll || cudaMemcpy(h_ll, ext_ll_raw, ll_total_bytes, cudaMemcpyDeviceToHost) != cudaSuccess) {
      std::exit(2);
    }
    for (std::size_t i = 0; i < ll_total_bytes; ++i) {
      if (h_ll[i] != 0u) {
        std::fprintf(stderr, "[all_to_all] ext LL buffer not zeroed at byte %zu (got 0x%02x)\n",
                     i, h_ll[i]);
        std::exit(2);
      }
    }
    std::free(h_ll);
    res.barrier();
  }

  // Test both LL16 (<= 8192) and Simple (> 8192) tiers + exact boundary (8191/8192/8193) +
  // mixed LL16 <-> Simple <-> LL16 with spoofed-flag payload (salt=77) + 0xA5 canary!
  struct Case {
    std::size_t peer_bytes;
    std::uint32_t salt;
  };
  const Case cases[] = {
      {0, 1},
      {13, 2},
      {4096, 3},     // LL16 tier
      {8191, 4},     // LL16 upper boundary - 1 (unaligned tail)
      {8192, 5},     // LL16 exact upper boundary
      {8193, 6},     // Simple tier (crossover + 1)
      {4096, 7},     // Back to LL16 tier immediately after Simple
      {65536, 8},    // Simple tier
      {max_peer_bytes, 9},
  };

  for (const Case& c : cases) {
    const std::size_t payload_total = static_cast<std::size_t>(world_size) * c.peer_bytes;
    const std::size_t window = payload_total + 2 * kGuard;
    if (cudaMemsetAsync(d_dst, kCanary, window, stream) != cudaSuccess ||
        cudaMemsetAsync(d_errors, 0, sizeof(int), stream) != cudaSuccess) {
      std::exit(3);
    }
    if (c.peer_bytes > 0) {
      fill_a2a_src_kernel<<<32, 256, 0, stream>>>(d_src + kGuard, rank, world_size, c.peer_bytes,
                                                  c.salt);
    }
    minicomm::launch_all_to_all(g, ctrl, data, max_peer_bytes, 2, d_src + kGuard, d_dst + kGuard,
                                c.peer_bytes, stream, &ll_mem, ll_stride, kTimeoutNs);
    verify_a2a_dst_kernel<<<32, 256, 0, stream>>>(d_dst, window, kGuard, rank, world_size,
                                                  c.peer_bytes, c.salt, d_errors);
    int h_err = -1;
    if (cudaGetLastError() != cudaSuccess || cudaStreamSynchronize(stream) != cudaSuccess ||
        cudaMemcpy(&h_err, d_errors, sizeof(int), cudaMemcpyDeviceToHost) != cudaSuccess ||
        h_err != 0) {
      std::fprintf(stderr, "[all_to_all] W=%d rank=%d FAIL peer_bytes=%zu salt=%u errs=%d\n",
                   world_size, rank, c.peer_bytes, c.salt, h_err);
      std::exit(4);
    }
  }

  // Benchmark on W >= 2 BEFORE res.freeze() (so res.barrier() can bracket timing cleanly).
  double lat_4k_us = 0.0;
  double algbw = 0.0;
  double remote_bw = 0.0;
  if (run_bench && world_size >= 2) {
    constexpr int kWarmup = 10;
    constexpr int kSmallIters = 200;
    constexpr int kLargeIters = 30;

    // 1) 4 KiB/peer LL16 latency
    for (int i = 0; i < kWarmup; ++i) {
      minicomm::launch_all_to_all(g, ctrl, data, max_peer_bytes, 2, d_src, d_dst, 4096, stream,
                                  &ll_mem, ll_stride, kTimeoutNs);
    }
    if (cudaStreamSynchronize(stream) != cudaSuccess) std::exit(7);
    res.barrier();
    const auto s0 = std::chrono::steady_clock::now();
    for (int i = 0; i < kSmallIters; ++i) {
      minicomm::launch_all_to_all(g, ctrl, data, max_peer_bytes, 2, d_src, d_dst, 4096, stream,
                                  &ll_mem, ll_stride, kTimeoutNs);
    }
    if (cudaStreamSynchronize(stream) != cudaSuccess) std::exit(7);
    res.barrier();
    const auto s1 = std::chrono::steady_clock::now();

    // 2) 16 MiB/peer Simple remote BW = algbw * (W-1)/W
    for (int i = 0; i < kWarmup; ++i) {
      minicomm::launch_all_to_all(g, ctrl, data, max_peer_bytes, 2, d_src, d_dst, kBenchPeerBytes,
                                  stream, &ll_mem, ll_stride, kTimeoutNs);
    }
    if (cudaStreamSynchronize(stream) != cudaSuccess) std::exit(7);
    res.barrier();
    const auto l0 = std::chrono::steady_clock::now();
    for (int i = 0; i < kLargeIters; ++i) {
      minicomm::launch_all_to_all(g, ctrl, data, max_peer_bytes, 2, d_src, d_dst, kBenchPeerBytes,
                                  stream, &ll_mem, ll_stride, kTimeoutNs);
    }
    if (cudaStreamSynchronize(stream) != cudaSuccess) std::exit(7);
    res.barrier();
    const auto l1 = std::chrono::steady_clock::now();

    lat_4k_us = std::chrono::duration<double, std::micro>(s1 - s0).count() / kSmallIters;
    const double large_s = std::chrono::duration<double>(l1 - l0).count();
    const double total_rank_bytes = static_cast<double>(world_size) * kBenchPeerBytes;
    algbw = (total_rank_bytes * kLargeIters) / (large_s * 1e9);
    remote_bw = algbw * (static_cast<double>(world_size - 1) / world_size);
  }

  // Frozen CUDA Graph replay test covering mixed LL16 (4 KiB) + Simple (16 KiB) with
  // per-op verification inside the captured Graph!
  if (cudaMemsetAsync(d_errors, 0, sizeof(int), stream) != cudaSuccess) std::exit(5);
  fill_a2a_src_kernel<<<32, 256, 0, stream>>>(d_src + kGuard, rank, world_size, 16384, 91u);
  if (cudaStreamSynchronize(stream) != cudaSuccess) std::exit(5);

  cudaGraph_t graph = nullptr;
  cudaGraphExec_t graph_exec = nullptr;
  if (cudaStreamBeginCapture(stream, cudaStreamCaptureModeGlobal) != cudaSuccess) std::exit(5);
  fill_a2a_src_kernel<<<16, 256, 0, stream>>>(d_src + kGuard, rank, world_size, 4096, 90u);
  minicomm::launch_all_to_all(g, ctrl, data, max_peer_bytes, 2, d_src + kGuard, d_dst + kGuard,
                              4096, stream, &ll_mem, ll_stride, kTimeoutNs);
  verify_a2a_dst_kernel<<<16, 256, 0, stream>>>(
      d_dst + kGuard, static_cast<std::size_t>(world_size) * 4096, 0, rank, world_size, 4096, 90u,
      d_errors);
  fill_a2a_src_kernel<<<16, 256, 0, stream>>>(d_src + kGuard, rank, world_size, 16384, 91u);
  minicomm::launch_all_to_all(g, ctrl, data, max_peer_bytes, 2, d_src + kGuard, d_dst + kGuard,
                              16384, stream, &ll_mem, ll_stride, kTimeoutNs);
  verify_a2a_dst_kernel<<<16, 256, 0, stream>>>(
      d_dst + kGuard, static_cast<std::size_t>(world_size) * 16384, 0, rank, world_size, 16384,
      91u, d_errors);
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
    std::fprintf(stderr, "[all_to_all] W=%d rank=%d mixed Graph verify FAIL errs=%d\n", world_size,
                 rank, g_err);
    std::exit(6);
  }
  cudaGraphExecDestroy(graph_exec);
  cudaGraphDestroy(graph);

  if (rank == 0) {
    if (run_bench && world_size >= 2) {
      std::printf(
          "[all_to_all] PASS (W=%d, 9 tier/boundary cases + stale-ext-LL clear + verified mixed "
          "Graph 0 errors; 4KiB=%.2f us, 16MiB/peer algbw=%.1f GB/s, remote_bw=%.1f GB/s/rank)\n",
          world_size, lat_4k_us, algbw, remote_bw);
    } else {
      std::printf(
          "[all_to_all] PASS (W=%d, 9 tier/boundary cases + stale-ext-LL clear + verified mixed "
          "Graph 0 errors)\n",
          world_size);
    }
    std::fflush(stdout);
  }

  cudaFree(d_errors);
  cudaFree(d_dst);
  cudaFree(d_src);
  cudaStreamDestroy(stream);
  res.destroy();
  cudaFree(ext_ll_raw);
  std::exit(0);
}

int run_world(int world_size, bool run_bench) {
  const std::string uds_path = "/tmp/minicomm_a2a_" + std::to_string(static_cast<long>(::getpid())) +
                               "_w" + std::to_string(world_size) + ".sock";
  pid_t pids[minicomm::kMaxRanks]{};
  for (int r = 0; r < world_size; ++r) {
    const pid_t pid = ::fork();
    if (pid < 0) return 1;
    if (pid == 0) run_rank(r, world_size, uds_path, run_bench);
    pids[r] = pid;
  }
  int fails = 0;
  for (int r = 0; r < world_size; ++r) {
    int st = 0;
    if (::waitpid(pids[r], &st, 0) < 0 || !WIFEXITED(st) || WEXITSTATUS(st) != 0) {
      std::fprintf(stderr, "[all_to_all] W=%d rank %d failed (status=0x%x)\n", world_size, r, st);
      ++fails;
    }
  }
  return fails;
}

int run_ll_guard_death_test(bool test_alias) {
  const pid_t pid = ::fork();
  if (pid < 0) return 1;
  if (pid == 0) {
    const std::string uds = "/tmp/minicomm_a2a_guard_" +
                            std::to_string(static_cast<long>(::getpid())) +
                            (test_alias ? "_alias.sock" : "_depth.sock");
    minicomm::CommResources res;
    res.init(minicomm::ResourceConfig{0, 1, 0, uds, 5000});
    const auto g = res.group();
    const int data_id = res.alloc_buffer(4096);
    const int ctrl_id = res.alloc_buffer(sizeof(minicomm::ChannelCtrl));
    const int ll_id = res.alloc_buffer(32);  // Fits depth=1*stride=16, OOB for depth=2*stride=32
    const auto data = res.buffer_mem(data_id);
    const auto ctrl = minicomm::make_peer_ctrl(g, res.buffer_mem(ctrl_id));
    const auto ll_mem = test_alias ? data : res.buffer_mem(ll_id);
    const std::size_t stride = test_alias ? 16u : 32u;
    minicomm::launch_all_to_all(g, ctrl, data, 1024, /*depth=*/2, nullptr, nullptr, 0, nullptr,
                                &ll_mem, stride, kTimeoutNs);
    std::exit(0);
  }
  int st = 0;
  if (::waitpid(pid, &st, 0) < 0 || !WIFSIGNALED(st) || WTERMSIG(st) != SIGABRT) {
    std::fprintf(stderr, "[all_to_all] LL guard(%s) death test failed (status=0x%x)\n",
                 test_alias ? "alias" : "depth_oob", st);
    return 1;
  }
  std::printf("[all_to_all] PASS (LL %s guard SIGABRT)\n", test_alias ? "alias" : "depth_oob");
  std::fflush(stdout);
  return 0;
}

}  // namespace

int main(int argc, char** argv) {
  int max_w = 2;
  bool run_bench = true;
  bool run_abort_tests = true;
  for (int i = 1; i < argc; ++i) {
    if (std::strcmp(argv[i], "--no-bench") == 0) {
      run_bench = false;
    } else if (std::strcmp(argv[i], "--no-abort-tests") == 0) {
      run_abort_tests = false;
    } else {
      max_w = std::atoi(argv[i]);
    }
  }
  int fails = 0;
  if (run_abort_tests) {
    fails += run_ll_guard_death_test(false);
    fails += run_ll_guard_death_test(true);
  }
  fails += run_world(1, false);
  if (max_w >= 2) fails += run_world(2, run_bench);
  if (max_w >= 4) fails += run_world(4, run_bench);
  if (max_w >= 8) fails += run_world(8, false);
  return fails == 0 ? 0 : 1;
}
