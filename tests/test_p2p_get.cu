#include "minicomm/p2p.cuh"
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
#include <iterator>
#include <string>

namespace {

constexpr std::uint8_t kCanary = 0xA5u;
constexpr std::size_t kGuard = 4096;
constexpr std::size_t kBenchBytes = 16u << 20;
constexpr std::size_t kBufBytes = kBenchBytes + 2 * kGuard;
constexpr int kGridB = 64;
constexpr int kBlockB = 256;

__device__ __forceinline__ std::uint8_t byte_pattern(std::size_t idx, std::uint32_t salt) {
  std::uint64_t x =
      static_cast<std::uint64_t>(idx) ^ (static_cast<std::uint64_t>(salt) * 0x9E3779B97F4A7C15ULL);
  x ^= x >> 33;
  x *= 0xFF51AFD7ED558CCDULL;
  x ^= x >> 33;
  const std::uint8_t v = static_cast<std::uint8_t>(x & 0xFFu);
  return (v == kCanary) ? static_cast<std::uint8_t>(v ^ 0x01u) : v;
}

__global__ void fill_src_kernel(std::uint8_t* src, std::size_t bytes, std::uint32_t salt) {
  const std::size_t tid = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  const std::size_t stride = static_cast<std::size_t>(gridDim.x) * blockDim.x;
  for (std::size_t i = tid; i < bytes; i += stride) src[i] = byte_pattern(i, salt);
}

__global__ void get_kernel(void* local_dst, const void* remote_src, std::size_t bytes) {
  minicomm::get_bytes(local_dst, remote_src, bytes, blockIdx.x * blockDim.x + threadIdx.x,
                      gridDim.x * blockDim.x);
}

__global__ void put_kernel(void* remote_dst, const void* local_src, std::size_t bytes) {
  minicomm::put_bytes(remote_dst, local_src, bytes, blockIdx.x * blockDim.x + threadIdx.x,
                      gridDim.x * blockDim.x);
}

__global__ void verify_buf_kernel(const std::uint8_t* buf, std::size_t total_bytes,
                                  std::size_t dst_off, std::size_t bytes, std::uint32_t salt,
                                  int* out_errors) {
  const std::size_t tid = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  const std::size_t stride = static_cast<std::size_t>(gridDim.x) * blockDim.x;
  int local_err = 0;
  for (std::size_t i = tid; i < total_bytes; i += stride) {
    const std::uint8_t expected =
        (i >= dst_off && i < dst_off + bytes) ? byte_pattern(i - dst_off, salt) : kCanary;
    if (buf[i] != expected) ++local_err;
  }
  if (local_err > 0) atomicAdd(out_errors, local_err);
}

struct CaseSpec {
  std::size_t bytes;
  std::size_t src_off;
  std::size_t dst_off;
};

void run_rank(int rank, const std::string& uds_path, bool run_bench) {
  minicomm::ResourceConfig cfg{rank, 2, rank, uds_path, 10000};
  minicomm::CommResources res;
  res.init(cfg);
  const int src_id = res.alloc_buffer(kBufBytes);
  const int dst_id = res.alloc_buffer(kBufBytes);
  const minicomm::PeerBufferView src_v = res.buffer_view(src_id);
  const minicomm::PeerBufferView dst_v = res.buffer_view(dst_id);

  cudaStream_t stream = nullptr;
  int* d_errors = nullptr;
  if (cudaStreamCreate(&stream) != cudaSuccess || cudaMalloc(&d_errors, sizeof(int)) != cudaSuccess) {
    std::exit(2);
  }

  const CaseSpec cases[] = {
      {0, 0, 0},       {1, 1, 1},       {13, 1, 1},   {15, 1, 5},   {16, 0, 0},   {17, 1, 2},
      {32, 1, 1},      {4095, 1, 1},    {4096, 1, 5}, {4099, 1, 2}, {kBenchBytes, 0, 0},
  };

  std::uint32_t salt = 21;
  for (const CaseSpec& c : cases) {
    const std::size_t check_window = (c.bytes < 65536) ? (c.bytes + 2 * kGuard) : kBufBytes;
    const std::size_t dst_pos = kGuard + c.dst_off;
    const std::size_t src_pos = kGuard + c.src_off;

    if (cudaMemsetAsync(dst_v.ptrs[rank], kCanary, check_window, stream) != cudaSuccess ||
        cudaMemsetAsync(d_errors, 0, sizeof(int), stream) != cudaSuccess) {
      std::exit(3);
    }
    if (rank == 0 && c.bytes > 0) {
      fill_src_kernel<<<kGridB, kBlockB, 0, stream>>>(
          static_cast<std::uint8_t*>(src_v.ptrs[0]) + src_pos, c.bytes, salt);
    }
    if (cudaStreamSynchronize(stream) != cudaSuccess) std::exit(3);
    res.barrier();  // Wait for remote rank 0 fill to complete before rank 1 pulls.

    if (rank == 1) {
      get_kernel<<<kGridB, kBlockB, 0, stream>>>(
          static_cast<std::uint8_t*>(dst_v.ptrs[1]) + dst_pos,
          static_cast<const std::uint8_t*>(src_v.ptrs[0]) + src_pos, c.bytes);
      verify_buf_kernel<<<kGridB, kBlockB, 0, stream>>>(
          static_cast<const std::uint8_t*>(dst_v.ptrs[1]), check_window, dst_pos, c.bytes, salt,
          d_errors);
      int h_err = -1;
      if (cudaGetLastError() != cudaSuccess || cudaStreamSynchronize(stream) != cudaSuccess ||
          cudaMemcpy(&h_err, d_errors, sizeof(int), cudaMemcpyDeviceToHost) != cudaSuccess ||
          h_err != 0) {
        std::fprintf(stderr, "[p2p_get] FAIL bytes=%zu src_off=%zu dst_off=%zu errs=%d\n",
                     c.bytes, c.src_off, c.dst_off, h_err);
        std::exit(5);
      }
    }
    res.barrier();  // Wait for rank 1 pull to finish before rank 0 overwrites src in next case.
    ++salt;
  }

  if (run_bench) {
    constexpr int kWarmup = 10;
    constexpr int kIters = 50;
    const int peer = 1 - rank;
    const std::uint32_t my_salt = static_cast<std::uint32_t>(200 + rank);
    const std::uint32_t peer_salt = static_cast<std::uint32_t>(200 + peer);

    fill_src_kernel<<<kGridB, kBlockB, 0, stream>>>(
        static_cast<std::uint8_t*>(src_v.ptrs[rank]), kBenchBytes, my_salt);
    if (cudaStreamSynchronize(stream) != cudaSuccess) std::exit(6);
    res.barrier();

    auto bench_pair = [&](bool is_get, double* uni_gbps, double* bi_gbps) {
      // Unidirectional: warmup -> reset dst -> frozen timed window -> verify rank 1 dst
      for (int i = 0; i < kWarmup; ++i) {
        if (is_get && rank == 1) {
          get_kernel<<<kGridB, kBlockB, 0, stream>>>(dst_v.ptrs[1], src_v.ptrs[0], kBenchBytes);
        } else if (!is_get && rank == 0) {
          put_kernel<<<kGridB, kBlockB, 0, stream>>>(dst_v.ptrs[1], src_v.ptrs[0], kBenchBytes);
        }
      }
      if (cudaStreamSynchronize(stream) != cudaSuccess) std::exit(6);
      res.barrier();
      if (rank == 1) {
        if (cudaMemsetAsync(dst_v.ptrs[1], kCanary, kBenchBytes, stream) != cudaSuccess ||
            cudaMemsetAsync(d_errors, 0, sizeof(int), stream) != cudaSuccess ||
            cudaStreamSynchronize(stream) != cudaSuccess) {
          std::exit(6);
        }
      }
      res.barrier();

      const auto t0 = std::chrono::steady_clock::now();
      minicomm::freeze_runtime();
      const minicomm::WrapStats wb = minicomm::wrap_stats();
      for (int i = 0; i < kIters; ++i) {
        if (is_get && rank == 1) {
          get_kernel<<<kGridB, kBlockB, 0, stream>>>(dst_v.ptrs[1], src_v.ptrs[0], kBenchBytes);
        } else if (!is_get && rank == 0) {
          put_kernel<<<kGridB, kBlockB, 0, stream>>>(dst_v.ptrs[1], src_v.ptrs[0], kBenchBytes);
        }
      }
      const minicomm::WrapStats wa = minicomm::wrap_stats();
      minicomm::reset_runtime_freeze_for_test();
      if (std::memcmp(&wb, &wa, sizeof(wb)) != 0) std::exit(7);
      if (cudaStreamSynchronize(stream) != cudaSuccess) std::exit(6);
      res.barrier();
      const auto t1 = std::chrono::steady_clock::now();

      if (rank == 1) {
        verify_buf_kernel<<<kGridB, kBlockB, 0, stream>>>(
            static_cast<const std::uint8_t*>(dst_v.ptrs[1]), kBenchBytes, 0, kBenchBytes,
            peer_salt, d_errors);
        int uni_err = -1;
        if (cudaStreamSynchronize(stream) != cudaSuccess ||
            cudaMemcpy(&uni_err, d_errors, sizeof(int), cudaMemcpyDeviceToHost) != cudaSuccess ||
            uni_err != 0) {
          std::fprintf(stderr, "[p2p_get] uni verify FAIL (is_get=%d, errs=%d)\n",
                       is_get ? 1 : 0, uni_err);
          std::exit(8);
        }
      }
      res.barrier();

      // Bidirectional: warmup -> reset dst -> frozen timed window -> verify both ranks
      for (int i = 0; i < kWarmup; ++i) {
        if (is_get) {
          get_kernel<<<kGridB, kBlockB, 0, stream>>>(dst_v.ptrs[rank], src_v.ptrs[peer], kBenchBytes);
        } else {
          put_kernel<<<kGridB, kBlockB, 0, stream>>>(dst_v.ptrs[peer], src_v.ptrs[rank], kBenchBytes);
        }
      }
      if (cudaStreamSynchronize(stream) != cudaSuccess) std::exit(6);
      res.barrier();
      if (cudaMemsetAsync(dst_v.ptrs[rank], kCanary, kBenchBytes, stream) != cudaSuccess ||
          cudaMemsetAsync(d_errors, 0, sizeof(int), stream) != cudaSuccess ||
          cudaStreamSynchronize(stream) != cudaSuccess) {
        std::exit(6);
      }
      res.barrier();

      const auto b0 = std::chrono::steady_clock::now();
      minicomm::freeze_runtime();
      const minicomm::WrapStats bwb = minicomm::wrap_stats();
      for (int i = 0; i < kIters; ++i) {
        if (is_get) {
          get_kernel<<<kGridB, kBlockB, 0, stream>>>(dst_v.ptrs[rank], src_v.ptrs[peer], kBenchBytes);
        } else {
          put_kernel<<<kGridB, kBlockB, 0, stream>>>(dst_v.ptrs[peer], src_v.ptrs[rank], kBenchBytes);
        }
      }
      const minicomm::WrapStats bwa = minicomm::wrap_stats();
      minicomm::reset_runtime_freeze_for_test();
      if (std::memcmp(&bwb, &bwa, sizeof(bwb)) != 0) std::exit(7);
      if (cudaStreamSynchronize(stream) != cudaSuccess) std::exit(6);
      res.barrier();
      const auto b1 = std::chrono::steady_clock::now();

      verify_buf_kernel<<<kGridB, kBlockB, 0, stream>>>(
          static_cast<const std::uint8_t*>(dst_v.ptrs[rank]), kBenchBytes, 0, kBenchBytes, peer_salt,
          d_errors);
      int bi_err = -1;
      if (cudaStreamSynchronize(stream) != cudaSuccess ||
          cudaMemcpy(&bi_err, d_errors, sizeof(int), cudaMemcpyDeviceToHost) != cudaSuccess ||
          bi_err != 0) {
        std::fprintf(stderr, "[p2p_get] rank %d bidir verify FAIL (is_get=%d, errs=%d)\n",
                     rank, is_get ? 1 : 0, bi_err);
        std::exit(8);
      }
      res.barrier();

      const double uni_s = std::chrono::duration<double>(t1 - t0).count();
      const double bi_s = std::chrono::duration<double>(b1 - b0).count();
      *uni_gbps = (static_cast<double>(kBenchBytes) * kIters) / (uni_s * 1e9);
      *bi_gbps = (2.0 * static_cast<double>(kBenchBytes) * kIters) / (bi_s * 1e9);
    };

    double get_uni = 0.0, get_bi = 0.0, put_uni = 0.0, put_bi = 0.0;
    bench_pair(true, &get_uni, &get_bi);
    bench_pair(false, &put_uni, &put_bi);

    if (rank == 0) {
      std::printf(
          "[p2p_get] PASS (%zu cases 0 errors; 16MiB get uni=%.1f / bidir=%.1f GB/s vs put "
          "uni=%.1f / bidir=%.1f GB/s)\n",
          std::size(cases), get_uni, get_bi, put_uni, put_bi);
      std::fflush(stdout);
    }
  } else if (rank == 0) {
    std::printf("[p2p_get] PASS (%zu cases 0 errors, bench skipped)\n", std::size(cases));
    std::fflush(stdout);
  }

  cudaFree(d_errors);
  cudaStreamDestroy(stream);
  res.destroy();
  std::exit(0);
}

}  // namespace

int main(int argc, char** argv) {
  bool run_bench = true;
  for (int i = 1; i < argc; ++i) {
    if (std::strcmp(argv[i], "--no-bench") == 0) run_bench = false;
  }
  const std::string uds_path =
      "/tmp/minicomm_p2p_get_" + std::to_string(static_cast<long>(::getpid())) + ".sock";
  pid_t pids[2]{};
  for (int r = 0; r < 2; ++r) {
    const pid_t pid = ::fork();
    if (pid < 0) return 1;
    if (pid == 0) run_rank(r, uds_path, run_bench);
    pids[r] = pid;
  }
  int fails = 0;
  for (int r = 0; r < 2; ++r) {
    int st = 0;
    if (::waitpid(pids[r], &st, 0) < 0 || !WIFEXITED(st) || WEXITSTATUS(st) != 0) {
      std::fprintf(stderr, "[p2p_get] rank %d failed (status=0x%x)\n", r, st);
      ++fails;
    }
  }
  return fails == 0 ? 0 : 1;
}
