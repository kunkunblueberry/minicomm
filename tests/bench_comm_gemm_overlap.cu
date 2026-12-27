#include "minicomm/bootstrap.hpp"
#include "minicomm/collective.cuh"
#include "minicomm/resources.hpp"

#include <cublas_v2.h>
#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <nccl.h>
#include <sys/wait.h>
#include <unistd.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>

namespace {

constexpr std::uint64_t kTimeoutNs = 5000000000ULL;
constexpr std::size_t kPeerBytes = 16u << 20;  // 16 MiB/peer
constexpr int kGemmM = 2048;
constexpr int kGemmN = 2048;
constexpr int kGemmK = 2048;

#define CUDA_CHECK(expr)                                                               \
  do {                                                                                 \
    cudaError_t _e = (expr);                                                           \
    if (_e != cudaSuccess) {                                                           \
      std::fprintf(stderr, "[overlap] CUDA error %d (%s) at %s:%d\n", int(_e),         \
                   cudaGetErrorString(_e), __FILE__, __LINE__);                        \
      std::exit(2);                                                                    \
    }                                                                                  \
  } while (0)

#define CUBLAS_CHECK(expr)                                                             \
  do {                                                                                 \
    cublasStatus_t _s = (expr);                                                        \
    if (_s != CUBLAS_STATUS_SUCCESS) {                                                 \
      std::fprintf(stderr, "[overlap] cuBLAS error %d at %s:%d\n", int(_s), __FILE__,  \
                   __LINE__);                                                          \
      std::exit(3);                                                                    \
    }                                                                                  \
  } while (0)

#define NCCL_CHECK(expr)                                                               \
  do {                                                                                 \
    ncclResult_t _r = (expr);                                                          \
    if (_r != ncclSuccess) {                                                           \
      std::fprintf(stderr, "[overlap] NCCL error %d (%s) at %s:%d\n", int(_r),         \
                   ncclGetErrorString(_r), __FILE__, __LINE__);                        \
      std::exit(4);                                                                    \
    }                                                                                  \
  } while (0)

__device__ __forceinline__ std::uint8_t comm_hash(int src, int dst, std::uint32_t salt,
                                                  std::size_t idx) {
  std::uint64_t x = (static_cast<std::uint64_t>(src) << 56) ^
                    (static_cast<std::uint64_t>(dst) << 48) ^
                    (static_cast<std::uint64_t>(salt) * 0x9E3779B97F4A7C15ULL) ^ idx;
  x ^= x >> 33;
  x *= 0xFF51AFD7ED558CCDULL;
  x ^= x >> 33;
  return static_cast<std::uint8_t>(x & 0xFFu);
}

__global__ void fill_comm_kernel(std::uint8_t* p, int me, int ws, std::size_t pb,
                                 std::uint32_t salt) {
  const std::size_t tot = static_cast<std::size_t>(ws) * pb;
  for (std::size_t i = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x; i < tot;
       i += static_cast<std::size_t>(gridDim.x) * blockDim.x) {
    p[i] = comm_hash(me, static_cast<int>(i / pb), salt, i % pb);
  }
}

__global__ void verify_comm_kernel(const std::uint8_t* p, int me, int ws, std::size_t pb,
                                   std::uint32_t salt, int* errs) {
  const std::size_t tot = static_cast<std::size_t>(ws) * pb;
  int e = 0;
  for (std::size_t i = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x; i < tot;
       i += static_cast<std::size_t>(gridDim.x) * blockDim.x) {
    if (p[i] != comm_hash(static_cast<int>(i / pb), me, salt, i % pb)) ++e;
  }
  if (e > 0) atomicAdd(errs, e);
}

__global__ void fill_bf16_kernel(__nv_bfloat16* p, std::size_t n, float val) {
  const __nv_bfloat16 bv = __float2bfloat16_rn(val);
  for (std::size_t i = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x; i < n;
       i += static_cast<std::size_t>(gridDim.x) * blockDim.x) {
    p[i] = bv;
  }
}

__global__ void verify_gemm_kernel(const __nv_bfloat16* c, std::size_t n, float expected,
                                   int* errs) {
  int e = 0;
  for (std::size_t i = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x; i < n;
       i += static_cast<std::size_t>(gridDim.x) * blockDim.x) {
    const float v = __bfloat162float(c[i]);
    if (!(fabsf(v - expected) <= 1e-2f)) ++e;  // Catches NaN/Inf as well as value mismatch.
  }
  if (e > 0) atomicAdd(errs, e);
}

double max_rank_us(minicomm::Bootstrap& boot, double my_us) {
  double all[minicomm::kMaxRanks]{};
  boot.allgather(&my_us, all, sizeof(double));
  double m = 0.0;
  for (int r = 0; r < boot.world_size(); ++r) m = std::max(m, all[r]);
  return m;
}

bool parse_int_strict(const char* s, int* out) {
  if (s == nullptr || *s == '\0') return false;
  char* end = nullptr;
  const long v = std::strtol(s, &end, 10);
  if (*end != '\0' || v < 0 || v > 1000000) return false;
  *out = static_cast<int>(v);
  return true;
}

void run_rank(int rank, int world_size, int gpu_offset, const std::string& uds_base) {
  minicomm::CommResources res;
  res.init(minicomm::ResourceConfig{rank, world_size, rank + gpu_offset, uds_base + "_res.sock",
                                    15000});
  minicomm::Bootstrap boot;
  boot.init(rank, world_size, uds_base + "_boot.sock", 15000);

  ncclUniqueId id{}, all_ids[minicomm::kMaxRanks]{};
  if (rank == 0) NCCL_CHECK(ncclGetUniqueId(&id));
  boot.allgather(&id, all_ids, sizeof(id));
  ncclComm_t nccl_comm = nullptr;
  NCCL_CHECK(ncclCommInitRank(&nccl_comm, world_size, all_ids[0], rank));

  cudaStream_t st_gemm = nullptr;
  cudaStream_t st_comm = nullptr;
  CUDA_CHECK(cudaStreamCreateWithFlags(&st_gemm, cudaStreamNonBlocking));
  CUDA_CHECK(cudaStreamCreateWithFlags(&st_comm, cudaStreamNonBlocking));
  cudaEvent_t ev_start = nullptr;
  cudaEvent_t ev_comm_done = nullptr;
  CUDA_CHECK(cudaEventCreateWithFlags(&ev_start, cudaEventDisableTiming));
  CUDA_CHECK(cudaEventCreateWithFlags(&ev_comm_done, cudaEventDisableTiming));

  cublasHandle_t cublas = nullptr;
  CUBLAS_CHECK(cublasCreate(&cublas));
  CUBLAS_CHECK(cublasSetStream(cublas, st_gemm));

  // Completely independent GEMM buffers vs Comm buffers.
  const std::size_t n_a = static_cast<std::size_t>(kGemmM) * kGemmK;
  const std::size_t n_b = static_cast<std::size_t>(kGemmK) * kGemmN;
  const std::size_t n_c = static_cast<std::size_t>(kGemmM) * kGemmN;
  __nv_bfloat16 *d_a = nullptr, *d_b = nullptr, *d_c = nullptr;
  CUDA_CHECK(cudaMalloc(&d_a, n_a * sizeof(__nv_bfloat16)));
  CUDA_CHECK(cudaMalloc(&d_b, n_b * sizeof(__nv_bfloat16)));
  CUDA_CHECK(cudaMalloc(&d_c, n_c * sizeof(__nv_bfloat16)));
  fill_bf16_kernel<<<64, 256, 0, st_gemm>>>(d_a, n_a, 0.5f);
  fill_bf16_kernel<<<64, 256, 0, st_gemm>>>(d_b, n_b, 0.25f);
  CUDA_CHECK(cudaMemsetAsync(d_c, 0, n_c * sizeof(__nv_bfloat16), st_gemm));

  const std::size_t io_bytes = static_cast<std::size_t>(world_size) * kPeerBytes;
  void *d_src = nullptr, *d_dst = nullptr;
  NCCL_CHECK(ncclMemAlloc(&d_src, io_bytes));
  NCCL_CHECK(ncclMemAlloc(&d_dst, io_bytes));
  void *reg_src = nullptr, *reg_dst = nullptr;
  NCCL_CHECK(ncclCommRegister(nccl_comm, d_src, io_bytes, &reg_src));
  NCCL_CHECK(ncclCommRegister(nccl_comm, d_dst, io_bytes, &reg_dst));
  const int sid = res.register_buffer(d_src, io_bytes);
  const int cid = res.alloc_buffer(sizeof(minicomm::ChannelCtrl));
  const auto g = res.group();
  const auto src_mem = res.buffer_mem(sid);
  const auto ctrl = minicomm::make_peer_ctrl(g, res.buffer_mem(cid));
  int* d_err = nullptr;
  CUDA_CHECK(cudaMalloc(&d_err, sizeof(int)));

  const float alpha = 1.0f;
  const float beta = 0.0f;
  auto launch_gemm = [&]() {
    CUBLAS_CHECK(cublasGemmEx(cublas, CUBLAS_OP_N, CUBLAS_OP_N, kGemmM, kGemmN, kGemmK, &alpha, d_a,
                              CUDA_R_16BF, kGemmM, d_b, CUDA_R_16BF, kGemmK, &beta, d_c,
                              CUDA_R_16BF, kGemmM, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP));
  };

  auto run_comm = [&](int mode_ctas) {
    if (mode_ctas == 0) {
      NCCL_CHECK(ncclGroupStart());
      for (int p = 0; p < world_size; ++p) {
        NCCL_CHECK(ncclSend(static_cast<const std::uint8_t*>(d_src) + p * kPeerBytes, kPeerBytes,
                            ncclUint8, p, nccl_comm, st_comm));
        NCCL_CHECK(ncclRecv(static_cast<std::uint8_t*>(d_dst) + p * kPeerBytes, kPeerBytes,
                            ncclUint8, p, nccl_comm, st_comm));
      }
      NCCL_CHECK(ncclGroupEnd());
    } else {
      minicomm::launch_all_to_all_direct(g, ctrl, src_mem, d_dst, kPeerBytes, st_comm, kTimeoutNs,
                                         mode_ctas);
    }
  };

  // Verify BOTH GEMM output and Comm output under simultaneous 2-stream overlap!
  auto verify_overlap = [&](int mode_ctas, std::uint32_t salt) {
    fill_comm_kernel<<<64, 256, 0, st_comm>>>(static_cast<std::uint8_t*>(d_src), rank, world_size,
                                             kPeerBytes, salt);
    CUDA_CHECK(cudaMemsetAsync(d_dst, 0xA5, io_bytes, st_comm));
    CUDA_CHECK(cudaMemsetAsync(d_c, 0, n_c * sizeof(__nv_bfloat16), st_gemm));
    CUDA_CHECK(cudaMemsetAsync(d_err, 0, sizeof(int), st_gemm));
    CUDA_CHECK(cudaStreamSynchronize(st_gemm));
    CUDA_CHECK(cudaStreamSynchronize(st_comm));
    boot.barrier();

    CUDA_CHECK(cudaEventRecord(ev_start, st_gemm));
    CUDA_CHECK(cudaStreamWaitEvent(st_comm, ev_start, 0));
    launch_gemm();
    run_comm(mode_ctas);
    CUDA_CHECK(cudaEventRecord(ev_comm_done, st_comm));
    CUDA_CHECK(cudaStreamWaitEvent(st_gemm, ev_comm_done, 0));

    verify_gemm_kernel<<<64, 256, 0, st_gemm>>>(d_c, n_c, static_cast<float>(kGemmK) * 0.125f,
                                                d_err);
    verify_comm_kernel<<<64, 256, 0, st_gemm>>>(static_cast<const std::uint8_t*>(d_dst), rank,
                                                world_size, kPeerBytes, salt, d_err);
    int h_err = -1;
    CUDA_CHECK(cudaStreamSynchronize(st_gemm));
    CUDA_CHECK(cudaMemcpy(&h_err, d_err, sizeof(int), cudaMemcpyDeviceToHost));
    if (h_err != 0) {
      std::fprintf(stderr, "[overlap] VERIFY FAIL mode=%d rank=%d errs=%d\n", mode_ctas, rank,
                   h_err);
      std::exit(5);
    }
  };

  constexpr int kWarmup = 6;
  constexpr int kIters = 25;
  auto time_gemm_only = [&]() -> double {
    for (int i = 0; i < kWarmup; ++i) launch_gemm();
    CUDA_CHECK(cudaStreamSynchronize(st_gemm));
    boot.barrier();
    const auto t0 = std::chrono::steady_clock::now();
    for (int i = 0; i < kIters; ++i) launch_gemm();
    CUDA_CHECK(cudaStreamSynchronize(st_gemm));
    const auto t1 = std::chrono::steady_clock::now();
    return max_rank_us(boot, std::chrono::duration<double, std::micro>(t1 - t0).count() / kIters);
  };

  auto time_comm_only = [&](int mode_ctas) -> double {
    for (int i = 0; i < kWarmup; ++i) run_comm(mode_ctas);
    CUDA_CHECK(cudaStreamSynchronize(st_comm));
    boot.barrier();
    const auto t0 = std::chrono::steady_clock::now();
    for (int i = 0; i < kIters; ++i) run_comm(mode_ctas);
    CUDA_CHECK(cudaStreamSynchronize(st_comm));
    const auto t1 = std::chrono::steady_clock::now();
    return max_rank_us(boot, std::chrono::duration<double, std::micro>(t1 - t0).count() / kIters);
  };

  auto time_overlap = [&](int mode_ctas) -> double {
    auto step = [&]() {
      CUDA_CHECK(cudaEventRecord(ev_start, st_gemm));
      CUDA_CHECK(cudaStreamWaitEvent(st_comm, ev_start, 0));
      launch_gemm();
      run_comm(mode_ctas);
      CUDA_CHECK(cudaEventRecord(ev_comm_done, st_comm));
      CUDA_CHECK(cudaStreamWaitEvent(st_gemm, ev_comm_done, 0));
    };
    for (int i = 0; i < kWarmup; ++i) step();
    CUDA_CHECK(cudaStreamSynchronize(st_gemm));
    boot.barrier();
    const auto t0 = std::chrono::steady_clock::now();
    for (int i = 0; i < kIters; ++i) step();
    CUDA_CHECK(cudaStreamSynchronize(st_gemm));
    const auto t1 = std::chrono::steady_clock::now();
    return max_rank_us(boot, std::chrono::duration<double, std::micro>(t1 - t0).count() / kIters);
  };

  const double t_gemm = time_gemm_only();
  const int modes[] = {0, 16, 24, 48, 96};  // 0 = NCCL-reg, >0 = Direct Pull max_ctas
  for (int idx = 0; idx < 5; ++idx) {
    const int m = modes[idx];
    if (m > 0 && m < world_size) continue;
    verify_overlap(m, 300u + static_cast<std::uint32_t>(idx));
  }
  boot.barrier();
  if (rank == 0) {
    std::printf(
        "\n=== Comm(16MiB/peer) + BF16-GEMM(2048^3) Overlap W=%d (all modes verified 0 errs) ===\n",
        world_size);
    std::printf("%-14s | %8s | %8s | %9s | %9s | %9s\n", "Backend(CTAs)", "T_gemm", "T_comm",
                "T_serial", "T_overlap", "Eff(%)");
  }

  for (int idx = 0; idx < 5; ++idx) {
    const int m = modes[idx];
    if (m > 0 && m < world_size) continue;
    const double t_comm = time_comm_only(m);
    const double t_ovl = time_overlap(m);
    const double t_ser = t_gemm + t_comm;
    const double eff = ((t_ser - t_ovl) / std::min(t_gemm, t_comm)) * 100.0;
    const int actual_ctas = (m == 0) ? 0 : (world_size * (m / world_size));
    if (rank == 0) {
      char label[32];
      if (m == 0) {
        std::snprintf(label, sizeof(label), "NCCL-reg");
      } else {
        std::snprintf(label, sizeof(label), "MC(%d CTA)", actual_ctas);
      }
      std::printf("%-14s | %6.1fus | %6.1fus | %7.1fus | %7.1fus | %8.1f%%\n", label, t_gemm,
                  t_comm, t_ser, t_ovl, eff);
      std::fflush(stdout);
    }
  }

  CUDA_CHECK(cudaFree(d_err));
  CUDA_CHECK(cudaFree(d_c));
  CUDA_CHECK(cudaFree(d_b));
  CUDA_CHECK(cudaFree(d_a));
  CUBLAS_CHECK(cublasDestroy(cublas));
  CUDA_CHECK(cudaEventDestroy(ev_comm_done));
  CUDA_CHECK(cudaEventDestroy(ev_start));
  CUDA_CHECK(cudaStreamDestroy(st_comm));
  CUDA_CHECK(cudaStreamDestroy(st_gemm));
  NCCL_CHECK(ncclCommDeregister(nccl_comm, reg_dst));
  NCCL_CHECK(ncclCommDeregister(nccl_comm, reg_src));
  NCCL_CHECK(ncclCommDestroy(nccl_comm));
  boot.close();
  res.destroy();
  NCCL_CHECK(ncclMemFree(d_dst));
  NCCL_CHECK(ncclMemFree(d_src));
  std::exit(0);
}

}  // namespace

int main(int argc, char** argv) {
  int world_size = 2;
  int gpu_offset = 0;
  for (int i = 1; i < argc; ++i) {
    if (std::strcmp(argv[i], "--world") == 0) {
      if (i + 1 >= argc || !parse_int_strict(argv[++i], &world_size)) {
        std::fprintf(stderr, "[overlap] FATAL: invalid or missing --world value\n");
        return 1;
      }
    } else if (std::strcmp(argv[i], "--gpu-offset") == 0) {
      if (i + 1 >= argc || !parse_int_strict(argv[++i], &gpu_offset)) {
        std::fprintf(stderr, "[overlap] FATAL: invalid or missing --gpu-offset value\n");
        return 1;
      }
    } else {
      std::fprintf(stderr, "[overlap] FATAL: unknown argument '%s'\n", argv[i]);
      return 1;
    }
  }
  if (world_size < 1 || world_size > minicomm::kMaxRanks || gpu_offset < 0 ||
      gpu_offset > minicomm::kMaxRanks - world_size) {
    std::fprintf(stderr, "[overlap] FATAL: invalid --world %d --gpu-offset %d\n", world_size,
                 gpu_offset);
    return 1;
  }
  const std::string uds_base =
      "/tmp/minicomm_ovl_" + std::to_string(static_cast<long>(::getpid()));
  pid_t pids[minicomm::kMaxRanks]{};
  for (int r = 0; r < world_size; ++r) {
    const pid_t pid = ::fork();
    if (pid < 0) return 1;
    if (pid == 0) run_rank(r, world_size, gpu_offset, uds_base);
    pids[r] = pid;
  }
  int fails = 0;
  for (int r = 0; r < world_size; ++r) {
    int st = 0;
    if (::waitpid(pids[r], &st, 0) < 0 || !WIFEXITED(st) || WEXITSTATUS(st) != 0) {
      std::fprintf(stderr, "[overlap] rank %d failed (status=0x%x)\n", r, st);
      ++fails;
    }
  }
  return fails == 0 ? 0 : 1;
}
