#include "minicomm/allreduce.cuh"
#include "minicomm/bootstrap.hpp"
#include "minicomm/resources.hpp"

#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <nccl.h>
#include <sys/wait.h>
#include <unistd.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

namespace {

constexpr std::uint64_t kTimeoutNs = 10000000000ULL;
constexpr std::size_t kMaxBytes = 64u * 1024u * 1024u;  // 64 MiB

#define CUDA_OK(expr)                                                                  \
  do {                                                                                 \
    const cudaError_t _e = (expr);                                                     \
    if (_e != cudaSuccess) {                                                           \
      std::fprintf(stderr, "[bench_ar] CUDA error %s at line %d\n",                    \
                   cudaGetErrorString(_e), __LINE__);                                  \
      std::exit(2);                                                                    \
    }                                                                                  \
  } while (0)

#define NCCL_OK(expr)                                                                  \
  do {                                                                                 \
    const ncclResult_t _r = (expr);                                                    \
    if (_r != ncclSuccess) {                                                           \
      std::fprintf(stderr, "[bench_ar] NCCL error %s at line %d\n",                    \
                   ncclGetErrorString(_r), __LINE__);                                  \
      std::exit(3);                                                                    \
    }                                                                                  \
  } while (0)

__global__ void fill_bf16_kernel(__nv_bfloat16* dst, std::size_t n, int rank) {
  const std::size_t tid = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  const std::size_t stride = static_cast<std::size_t>(gridDim.x) * blockDim.x;
  const float val = 0.25f * static_cast<float>(rank + 1);
  const __nv_bfloat16 b = __float2bfloat16_rn(val);
  for (std::size_t i = tid; i < n; i += stride) dst[i] = b;
}

__global__ void verify_bf16_const_kernel(const __nv_bfloat16* dst, std::size_t n, float expected,
                                         int* errors) {
  const std::size_t tid = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  const std::size_t stride = static_cast<std::size_t>(gridDim.x) * blockDim.x;
  int bad = 0;
  for (std::size_t i = tid; i < n; i += stride) {
    const float v = __bfloat162float(dst[i]);
    if (!(fabsf(v - expected) <= 1e-2f)) ++bad;
  }
  if (bad > 0) atomicAdd(errors, bad);
}

__global__ void verify_ag_bf16_kernel(const __nv_bfloat16* dst, std::size_t elems_per_rank, int ws,
                                      int* errors) {
  const std::size_t tid = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  const std::size_t stride = static_cast<std::size_t>(gridDim.x) * blockDim.x;
  const std::size_t total = elems_per_rank * static_cast<std::size_t>(ws);
  int bad = 0;
  for (std::size_t i = tid; i < total; i += stride) {
    const int r = static_cast<int>(i / elems_per_rank);
    const float exp = 0.25f * static_cast<float>(r + 1);
    const float v = __bfloat162float(dst[i]);
    if (!(fabsf(v - exp) <= 1e-2f)) ++bad;
  }
  if (bad > 0) atomicAdd(errors, bad);
}

template <typename Fn>
double bench_us(minicomm::Bootstrap& boot, cudaStream_t stream, int rank, int world_size,
                bool use_graph, int warmup, int iters, Fn&& fn) {
  cudaGraph_t gr = nullptr;
  cudaGraphExec_t ge = nullptr;
  if (use_graph) {
    CUDA_OK(cudaStreamBeginCapture(stream, cudaStreamCaptureModeGlobal));
    fn();
    CUDA_OK(cudaStreamEndCapture(stream, &gr));
    CUDA_OK(cudaGraphInstantiate(&ge, gr, nullptr, nullptr, 0));
    for (int i = 0; i < warmup; ++i) CUDA_OK(cudaGraphLaunch(ge, stream));
  } else {
    for (int i = 0; i < warmup; ++i) fn();
  }
  CUDA_OK(cudaStreamSynchronize(stream));
  boot.barrier();

  const auto t0 = std::chrono::steady_clock::now();
  if (use_graph) {
    for (int i = 0; i < iters; ++i) CUDA_OK(cudaGraphLaunch(ge, stream));
  } else {
    for (int i = 0; i < iters; ++i) fn();
  }
  CUDA_OK(cudaStreamSynchronize(stream));
  const double my_us =
      std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t0).count() /
      iters;
  if (use_graph) {
    CUDA_OK(cudaGraphExecDestroy(ge));
    CUDA_OK(cudaGraphDestroy(gr));
  }

  double all_us[minicomm::kMaxRanks]{};
  boot.allgather(&my_us, all_us, sizeof(double));
  double worst = 0.0;
  for (int r = 0; r < world_size; ++r) worst = std::max(worst, all_us[r]);
  (void)rank;
  return worst;
}

bool parse_int_strict(const char* s, int* out) {
  if (s == nullptr || *s == '\0') return false;
  char* end = nullptr;
  const long v = std::strtol(s, &end, 10);
  if (*end != '\0' || v < -1000000 || v > 1000000) return false;
  *out = static_cast<int>(v);
  return true;
}

void run_rank(int rank, int world_size, int gpu_offset, bool use_graph, const std::string& uds) {
  minicomm::Bootstrap boot;
  boot.init(rank, world_size, uds + "_boot.sock", 15000);

  minicomm::CommResources res;
  res.init(minicomm::ResourceConfig{rank, world_size, rank + gpu_offset, uds + "_res.sock", 15000});
  const minicomm::CommGroup g = res.group();

  ncclUniqueId nid{};
  if (rank == 0) NCCL_OK(ncclGetUniqueId(&nid));
  ncclUniqueId all_ids[minicomm::kMaxRanks]{};
  boot.allgather(&nid, all_ids, sizeof(ncclUniqueId));
  ncclComm_t comm = nullptr;
  NCCL_OK(ncclCommInitRank(&comm, world_size, all_ids[0], rank));

  cudaStream_t stream = nullptr;
  CUDA_OK(cudaStreamCreate(&stream));

  // Allocate ncclMemAlloc registered buffers (used by BOTH NCCL-reg and minicomm!) + cudaMalloc
  // buffers for NCCL-default baseline.
  void *reg_src = nullptr, *reg_dst = nullptr, *def_src = nullptr, *def_dst = nullptr;
  void *reg_h_src = nullptr, *reg_h_dst = nullptr;
  NCCL_OK(ncclMemAlloc(&reg_src, kMaxBytes));
  NCCL_OK(ncclMemAlloc(&reg_dst, kMaxBytes));
  NCCL_OK(ncclCommRegister(comm, reg_src, kMaxBytes, &reg_h_src));
  NCCL_OK(ncclCommRegister(comm, reg_dst, kMaxBytes, &reg_h_dst));
  CUDA_OK(cudaMalloc(&def_src, kMaxBytes));
  CUDA_OK(cudaMalloc(&def_dst, kMaxBytes));

  int* d_err = nullptr;
  CUDA_OK(cudaMalloc(&d_err, sizeof(int)));

  const int ctrl_id = res.alloc_buffer(sizeof(minicomm::ChannelCtrl));
  const int src_id = res.register_buffer(reg_src, kMaxBytes);
  const int dst_id = res.register_buffer(reg_dst, kMaxBytes);
  const auto ctrl = minicomm::make_peer_ctrl(g, res.buffer_mem(ctrl_id), 2);
  const auto mc_src = res.buffer_mem(src_id);
  const auto mc_dst = res.buffer_mem(dst_id);

  const float sum_expected = 0.25f * static_cast<float>(world_size * (world_size + 1) / 2);
  const std::size_t sizes[] = {
      4u << 10, 16u << 10, 64u << 10, 256u << 10,
      1u << 20, 4u << 20,  16u << 20, 64u << 20,
  };

  if (rank == 0) {
    std::printf("\n=== BF16 AllReduce W=%d (%s, GPU offset=%d, worst-rank) ===\n", world_size,
                use_graph ? "CUDA Graph" : "Eager", gpu_offset);
    std::printf("%-8s | %10s | %10s | %10s | %10s | %10s | %10s\n", "Bytes", "NCCL-def",
                "NCCL-reg", "MC-1shot", "MC-2step", "MC-auto", "MC-busBW");
  }

  for (std::size_t bytes : sizes) {
    const std::size_t elems = bytes / 2u;
    const int warmup = (bytes >= (16u << 20)) ? 5 : 15;
    const int iters = (bytes >= (16u << 20)) ? 20 : 100;

    // Pre-benchmark exact verification for MC-auto & NCCL-reg on every size!
    fill_bf16_kernel<<<64, 256, 0, stream>>>(static_cast<__nv_bfloat16*>(reg_src), elems, rank);
    fill_bf16_kernel<<<64, 256, 0, stream>>>(static_cast<__nv_bfloat16*>(def_src), elems, rank);
    CUDA_OK(cudaMemsetAsync(reg_dst, 0xA5, bytes, stream));
    CUDA_OK(cudaMemsetAsync(d_err, 0, sizeof(int), stream));
    minicomm::launch_allreduce_bf16(g, ctrl, mc_src, mc_dst, elems, stream, 0, kTimeoutNs);
    verify_bf16_const_kernel<<<64, 256, 0, stream>>>(static_cast<const __nv_bfloat16*>(reg_dst),
                                                     elems, sum_expected, d_err);
    int h_err = 0;
    CUDA_OK(cudaMemcpyAsync(&h_err, d_err, sizeof(int), cudaMemcpyDeviceToHost, stream));
    CUDA_OK(cudaStreamSynchronize(stream));
    if (h_err != 0) {
      std::fprintf(stderr, "[bench_ar] rank %d MC-auto verify FAILED (%d errs) bytes=%zu\n", rank,
                   h_err, bytes);
      std::exit(4);
    }

    CUDA_OK(cudaMemsetAsync(reg_dst, 0xA5, bytes, stream));
    CUDA_OK(cudaMemsetAsync(d_err, 0, sizeof(int), stream));
    NCCL_OK(ncclAllReduce(reg_src, reg_dst, elems, ncclBfloat16, ncclSum, comm, stream));
    verify_bf16_const_kernel<<<64, 256, 0, stream>>>(static_cast<const __nv_bfloat16*>(reg_dst),
                                                     elems, sum_expected, d_err);
    CUDA_OK(cudaMemcpyAsync(&h_err, d_err, sizeof(int), cudaMemcpyDeviceToHost, stream));
    CUDA_OK(cudaStreamSynchronize(stream));
    if (h_err != 0) {
      std::fprintf(stderr, "[bench_ar] rank %d NCCL-reg verify FAILED (%d errs) bytes=%zu\n", rank,
                   h_err, bytes);
      std::exit(5);
    }
    boot.barrier();

    const double us_def = bench_us(boot, stream, rank, world_size, use_graph, warmup, iters, [&]() {
      NCCL_OK(ncclAllReduce(def_src, def_dst, elems, ncclBfloat16, ncclSum, comm, stream));
    });
    const double us_reg = bench_us(boot, stream, rank, world_size, use_graph, warmup, iters, [&]() {
      NCCL_OK(ncclAllReduce(reg_src, reg_dst, elems, ncclBfloat16, ncclSum, comm, stream));
    });
    const double us_1s = bench_us(boot, stream, rank, world_size, use_graph, warmup, iters, [&]() {
      minicomm::launch_allreduce_1shot_bf16(g, ctrl, mc_src, reg_dst, elems, stream, 0, kTimeoutNs);
    });
    const double us_2s = bench_us(boot, stream, rank, world_size, use_graph, warmup, iters, [&]() {
      minicomm::launch_allreduce_2step_bf16(g, ctrl, mc_src, mc_dst, elems, stream, 0, kTimeoutNs);
    });
    const double us_auto =
        bench_us(boot, stream, rank, world_size, use_graph, warmup, iters, [&]() {
          minicomm::launch_allreduce_bf16(g, ctrl, mc_src, mc_dst, elems, stream, 0, kTimeoutNs);
        });
    const double factor = (world_size > 1) ? (2.0 * (world_size - 1) / world_size) : 1.0;
    const double busbw = (static_cast<double>(bytes) / 1e9) * factor / (us_auto * 1e-6);

    if (rank == 0) {
      char sz[32];
      if (bytes >= (1u << 20)) std::snprintf(sz, sizeof(sz), "%zu MiB", bytes >> 20);
      else std::snprintf(sz, sizeof(sz), "%zu KiB", bytes >> 10);
      std::printf("%-8s | %7.1f us | %7.1f us | %7.1f us | %7.1f us | %7.1f us | %6.1f GB/s\n", sz,
                  us_def, us_reg, us_1s, us_2s, us_auto, busbw);
      std::fflush(stdout);
    }
  }

  // Standalone ReduceScatter & AllGather benchmark (1 MiB & 16 MiB total, BF16) with verification.
  if (rank == 0) {
    std::printf("\n=== BF16 ReduceScatter & AllGather W=%d (%s) ===\n", world_size,
                use_graph ? "CUDA Graph" : "Eager");
    std::printf("%-14s | %10s | %10s | %10s | %10s\n", "Op / Total", "NCCL-reg", "MC", "NCCL-busBW",
                "MC-busBW");
  }
  const std::size_t rsag_sizes[] = {1u << 20, 16u << 20, 64u << 20};
  const double rsag_factor = (world_size > 1) ? (static_cast<double>(world_size - 1) / world_size) : 1.0;
  for (std::size_t bytes : rsag_sizes) {
    const std::size_t recv_elems = (bytes / 2u) / static_cast<std::size_t>(world_size);
    const std::size_t send_bytes = recv_elems * 2u;
    const std::size_t total_bytes = send_bytes * static_cast<std::size_t>(world_size);
    const int warmup = (bytes >= (16u << 20)) ? 5 : 15;
    const int iters = (bytes >= (16u << 20)) ? 20 : 100;

    // Verify ReduceScatter
    fill_bf16_kernel<<<64, 256, 0, stream>>>(static_cast<__nv_bfloat16*>(reg_src),
                                             recv_elems * world_size, rank);
    CUDA_OK(cudaMemsetAsync(reg_dst, 0xA5, send_bytes, stream));
    CUDA_OK(cudaMemsetAsync(d_err, 0, sizeof(int), stream));
    minicomm::launch_reduce_scatter_bf16(g, ctrl, mc_src, reg_dst, recv_elems, stream, 0,
                                         kTimeoutNs);
    verify_bf16_const_kernel<<<64, 256, 0, stream>>>(static_cast<const __nv_bfloat16*>(reg_dst),
                                                     recv_elems, sum_expected, d_err);
    int h_err = 0;
    CUDA_OK(cudaMemcpyAsync(&h_err, d_err, sizeof(int), cudaMemcpyDeviceToHost, stream));
    CUDA_OK(cudaStreamSynchronize(stream));
    if (h_err != 0) std::exit(6);
    boot.barrier();

    const double rs_nccl =
        bench_us(boot, stream, rank, world_size, use_graph, warmup, iters, [&]() {
          NCCL_OK(ncclReduceScatter(reg_src, reg_dst, recv_elems, ncclBfloat16, ncclSum, comm,
                                    stream));
        });
    const double rs_mc =
        bench_us(boot, stream, rank, world_size, use_graph, warmup, iters, [&]() {
          minicomm::launch_reduce_scatter_bf16(g, ctrl, mc_src, reg_dst, recv_elems, stream, 0,
                                               kTimeoutNs);
        });

    // Verify AllGather
    fill_bf16_kernel<<<64, 256, 0, stream>>>(static_cast<__nv_bfloat16*>(reg_src), recv_elems, rank);
    CUDA_OK(cudaMemsetAsync(reg_dst, 0xA5, total_bytes, stream));
    CUDA_OK(cudaMemsetAsync(d_err, 0, sizeof(int), stream));
    minicomm::launch_all_gather(g, ctrl, mc_src, reg_dst, send_bytes, stream, 0, kTimeoutNs);
    verify_ag_bf16_kernel<<<64, 256, 0, stream>>>(static_cast<const __nv_bfloat16*>(reg_dst),
                                                  recv_elems, world_size, d_err);
    CUDA_OK(cudaMemcpyAsync(&h_err, d_err, sizeof(int), cudaMemcpyDeviceToHost, stream));
    CUDA_OK(cudaStreamSynchronize(stream));
    if (h_err != 0) std::exit(7);
    boot.barrier();

    const double ag_nccl =
        bench_us(boot, stream, rank, world_size, use_graph, warmup, iters, [&]() {
          NCCL_OK(ncclAllGather(reg_src, reg_dst, recv_elems, ncclBfloat16, comm, stream));
        });
    const double ag_mc =
        bench_us(boot, stream, rank, world_size, use_graph, warmup, iters, [&]() {
          minicomm::launch_all_gather(g, ctrl, mc_src, reg_dst, send_bytes, stream, 0, kTimeoutNs);
        });

    if (rank == 0) {
      const double gb = static_cast<double>(total_bytes) / 1e9 * rsag_factor;
      std::printf("RS %2zu MiB      | %7.1f us | %7.1f us | %6.1f GB/s | %6.1f GB/s\n", bytes >> 20,
                  rs_nccl, rs_mc, gb / (rs_nccl * 1e-6), gb / (rs_mc * 1e-6));
      std::printf("AG %2zu MiB      | %7.1f us | %7.1f us | %6.1f GB/s | %6.1f GB/s\n", bytes >> 20,
                  ag_nccl, ag_mc, gb / (ag_nccl * 1e-6), gb / (ag_mc * 1e-6));
      std::fflush(stdout);
    }
  }

  boot.barrier();
  res.destroy();  // Destroy minicomm IPC mappings BEFORE ncclMemFree!
  CUDA_OK(cudaFree(d_err));
  CUDA_OK(cudaFree(def_dst));
  CUDA_OK(cudaFree(def_src));
  NCCL_OK(ncclCommDeregister(comm, reg_h_dst));
  NCCL_OK(ncclCommDeregister(comm, reg_h_src));
  NCCL_OK(ncclMemFree(reg_dst));
  NCCL_OK(ncclMemFree(reg_src));
  NCCL_OK(ncclCommDestroy(comm));
  CUDA_OK(cudaStreamDestroy(stream));
  boot.close();
  std::exit(0);
}

}  // namespace

int main(int argc, char** argv) {
  int world_size = 2;
  int gpu_offset = 0;
  bool use_graph = true;
  for (int i = 1; i < argc; ++i) {
    if (std::strcmp(argv[i], "--world") == 0 && i + 1 < argc) {
      if (!parse_int_strict(argv[++i], &world_size)) return 1;
    } else if (std::strcmp(argv[i], "--gpu-offset") == 0 && i + 1 < argc) {
      if (!parse_int_strict(argv[++i], &gpu_offset)) return 1;
    } else if (std::strcmp(argv[i], "--graph") == 0) {
      use_graph = true;
    } else if (std::strcmp(argv[i], "--eager") == 0) {
      use_graph = false;
    } else {
      std::fprintf(stderr, "Usage: %s [--world W] [--gpu-offset K] [--graph|--eager]\n", argv[0]);
      return 1;
    }
  }
  if (world_size < 1 || world_size > minicomm::kMaxRanks || gpu_offset < 0 ||
      gpu_offset > minicomm::kMaxRanks - world_size) {
    return 1;
  }

  const std::string uds = "/tmp/minicomm_bench_ar_" +
                          std::to_string(static_cast<long>(::getpid())) + "_w" +
                          std::to_string(world_size);
  pid_t pids[minicomm::kMaxRanks]{};
  for (int r = 0; r < world_size; ++r) {
    const pid_t pid = ::fork();
    if (pid < 0) return 1;
    if (pid == 0) run_rank(r, world_size, gpu_offset, use_graph, uds);
    pids[r] = pid;
  }
  int fails = 0;
  for (int r = 0; r < world_size; ++r) {
    int st = 0;
    if (::waitpid(pids[r], &st, 0) < 0 || !WIFEXITED(st) || WEXITSTATUS(st) != 0) {
      std::fprintf(stderr, "[bench_ar] rank %d failed (status=0x%x)\n", r, st);
      ++fails;
    }
  }
  return fails == 0 ? 0 : 1;
}
