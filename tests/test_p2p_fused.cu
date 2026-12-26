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
#include <string>

namespace {

constexpr int kBlock = 256;
constexpr std::size_t kMaxBytes = 4096;  // 4 KiB = 256 threads * 16B uint4
constexpr std::size_t kBufBytes = 2 * kMaxBytes;  // [0..4096): src, [4096..8192): rx
constexpr std::size_t kSrcOff = 0;
constexpr std::size_t kRxOff = kMaxBytes;
constexpr std::uint64_t kTimeoutNs = 5000000000ULL;

__device__ __forceinline__ std::uint64_t word_pattern(int dir, std::uint64_t seq, std::size_t idx) {
  std::uint64_t x = (static_cast<std::uint64_t>(dir) << 60) ^ (seq * 0x9E3779B97F4A7C15ULL) ^
                    (static_cast<std::uint64_t>(idx) * 0xBF58476D1CE4E5B9ULL);
  x ^= x >> 30;
  x *= 0xBF58476D1CE4E5B9ULL;
  return x ^ (x >> 27);
}

__global__ void fused_correctness_kernel(minicomm::P2PChannel ch, int rank, std::size_t bytes,
                                         int rounds, std::uint64_t base_seq, int* out_errors) {
  const std::size_t words = bytes / sizeof(std::uint64_t);
  auto* local_src = reinterpret_cast<std::uint64_t*>(static_cast<std::uint8_t*>(ch.local_data) + kSrcOff);
  auto* local_rx = reinterpret_cast<std::uint64_t*>(static_cast<std::uint8_t*>(ch.local_data) + kRxOff);
  int local_err = 0;

  for (int r = 0; r < rounds; ++r) {
    const std::uint64_t seq = base_seq + static_cast<std::uint64_t>(r) + 1;
    if (rank == 0) {
      for (std::size_t i = threadIdx.x; i < words; i += blockDim.x) {
        local_src[i] = word_pattern(0, seq, i);
      }
      __syncthreads();
      minicomm::put_with_signal(ch, kRxOff, kSrcOff, bytes, seq);

      minicomm::wait_signal_cta(ch, seq, kTimeoutNs);
      for (std::size_t i = threadIdx.x; i < words; i += blockDim.x) {
        if (local_rx[i] != word_pattern(1, seq, i)) ++local_err;
      }
      __syncthreads();
    } else {
      minicomm::wait_signal_cta(ch, seq, kTimeoutNs);
      for (std::size_t i = threadIdx.x; i < words; i += blockDim.x) {
        if (local_rx[i] != word_pattern(0, seq, i)) ++local_err;
      }
      for (std::size_t i = threadIdx.x; i < words; i += blockDim.x) {
        local_src[i] = word_pattern(1, seq, i);
      }
      __syncthreads();
      minicomm::put_with_signal(ch, kRxOff, kSrcOff, bytes, seq);
    }
  }
  if (local_err > 0) atomicAdd(out_errors, local_err);
}

// Host-launched kernels to compare fused single-CTA `put_with_signal` vs separate `put` + `signal`
// under identical host-submission + stream-ordering boundaries.
__global__ void fused_put_sig_kernel(minicomm::P2PChannel ch, std::size_t bytes, std::uint64_t seq) {
  minicomm::put_with_signal(ch, kRxOff, kSrcOff, bytes, seq);
}

__global__ void sep_put_kernel(minicomm::P2PChannel ch, std::size_t bytes) {
  minicomm::put_bytes(static_cast<std::uint8_t*>(ch.remote_data) + kRxOff,
                      static_cast<const std::uint8_t*>(ch.local_data) + kSrcOff, bytes,
                      threadIdx.x, blockDim.x);
}

__global__ void sep_sig_kernel(minicomm::P2PChannel ch, std::uint64_t seq) {
  if (threadIdx.x == 0) minicomm::signal_sys(ch.remote_sig, seq);
}

__global__ void wait_kernel(minicomm::P2PChannel ch, std::uint64_t seq) {
  if (threadIdx.x == 0) minicomm::wait_sys(ch.local_sig, seq, kTimeoutNs);
}

double bench_pingpong_us(minicomm::CommResources& res, const minicomm::P2PChannel& ch, int rank,
                         std::size_t bytes, bool fused, std::uint64_t* seq_io,
                         cudaStream_t stream) {
  constexpr int kWarmup = 50;
  constexpr int kIters = 500;

  auto issue_round = [&](std::uint64_t seq) {
    if (rank == 0) {
      if (fused) {
        fused_put_sig_kernel<<<1, kBlock, 0, stream>>>(ch, bytes, seq);
      } else {
        sep_put_kernel<<<1, kBlock, 0, stream>>>(ch, bytes);
        sep_sig_kernel<<<1, 1, 0, stream>>>(ch, seq);
      }
      wait_kernel<<<1, 1, 0, stream>>>(ch, seq);
    } else {
      wait_kernel<<<1, 1, 0, stream>>>(ch, seq);
      if (fused) {
        fused_put_sig_kernel<<<1, kBlock, 0, stream>>>(ch, bytes, seq);
      } else {
        sep_put_kernel<<<1, kBlock, 0, stream>>>(ch, bytes);
        sep_sig_kernel<<<1, 1, 0, stream>>>(ch, seq);
      }
    }
  };

  for (int i = 0; i < kWarmup; ++i) issue_round(++(*seq_io));
  if (cudaStreamSynchronize(stream) != cudaSuccess) std::exit(6);
  res.barrier();

  const auto t0 = std::chrono::steady_clock::now();
  minicomm::freeze_runtime();
  const minicomm::WrapStats wb = minicomm::wrap_stats();
  for (int i = 0; i < kIters; ++i) issue_round(++(*seq_io));
  const minicomm::WrapStats wa = minicomm::wrap_stats();
  minicomm::reset_runtime_freeze_for_test();
  if (std::memcmp(&wb, &wa, sizeof(wb)) != 0) std::exit(7);
  if (cudaStreamSynchronize(stream) != cudaSuccess) std::exit(6);
  res.barrier();
  const auto t1 = std::chrono::steady_clock::now();

  const double total_us = std::chrono::duration<double, std::micro>(t1 - t0).count();
  return total_us / (2.0 * static_cast<double>(kIters));
}

void run_rank(int rank, const std::string& uds_path, bool run_bench) {
  minicomm::ResourceConfig cfg{rank, 2, rank, uds_path, 10000};
  minicomm::CommResources res;
  res.init(cfg);
  const int data_id = res.alloc_buffer(kBufBytes);
  const int ctrl_id = res.alloc_buffer(sizeof(minicomm::SignalSlot));
  const minicomm::P2PChannel ch =
      minicomm::make_p2p_channel(res.buffer_view(data_id), res.buffer_view(ctrl_id), 1 - rank, 0);

  cudaStream_t stream = nullptr;
  int* d_errors = nullptr;
  if (cudaStreamCreate(&stream) != cudaSuccess || cudaMalloc(&d_errors, sizeof(int)) != cudaSuccess) {
    std::exit(2);
  }

  // Correctness across 0B, 8B, 64B, 4096B (4 KiB exercises all 256 threads with uint4).
  const std::size_t sizes[] = {0, 8, 64, 4096};
  std::uint64_t seq = 0;
  constexpr int kRounds = 100;
  for (std::size_t sz : sizes) {
    if (cudaMemsetAsync(d_errors, 0, sizeof(int), stream) != cudaSuccess ||
        cudaStreamSynchronize(stream) != cudaSuccess) {
      std::exit(3);
    }
    res.barrier();
    fused_correctness_kernel<<<1, kBlock, 0, stream>>>(ch, rank, sz, kRounds, seq, d_errors);
    int h_err = -1;
    if (cudaGetLastError() != cudaSuccess || cudaStreamSynchronize(stream) != cudaSuccess ||
        cudaMemcpy(&h_err, d_errors, sizeof(int), cudaMemcpyDeviceToHost) != cudaSuccess ||
        h_err != 0) {
      std::fprintf(stderr, "[p2p_fused] rank %d FAIL bytes=%zu errs=%d\n", rank, sz, h_err);
      std::exit(4);
    }
    seq += kRounds;
    res.barrier();
  }

  // Verify final signal counter reached expected monotone value on both ranks.
  std::uint64_t h_sig = 0;
  if (cudaMemcpy(&h_sig, ch.local_sig, sizeof(std::uint64_t), cudaMemcpyDeviceToHost) !=
          cudaSuccess ||
      h_sig != seq) {
    std::fprintf(stderr, "[p2p_fused] rank %d sig mismatch %llu != %llu\n", rank,
                 static_cast<unsigned long long>(h_sig), static_cast<unsigned long long>(seq));
    std::exit(5);
  }
  res.barrier();  // Ensure both ranks finish checking final seq before warmup publishes seq+1.

  if (run_bench) {
    const double f8 = bench_pingpong_us(res, ch, rank, 8, true, &seq, stream);
    const double s8 = bench_pingpong_us(res, ch, rank, 8, false, &seq, stream);
    const double f64 = bench_pingpong_us(res, ch, rank, 64, true, &seq, stream);
    const double s64 = bench_pingpong_us(res, ch, rank, 64, false, &seq, stream);
    const double f4k = bench_pingpong_us(res, ch, rank, 4096, true, &seq, stream);
    const double s4k = bench_pingpong_us(res, ch, rank, 4096, false, &seq, stream);
    if (rank == 0) {
      std::printf(
          "[p2p_fused] PASS (0B/8B/64B/4KiB 0 errors; half-RTT fused vs sep: 8B=%.2f/%.2f us, "
          "64B=%.2f/%.2f us, 4KiB=%.2f/%.2f us)\n",
          f8, s8, f64, s64, f4k, s4k);
      std::fflush(stdout);
    }
  } else if (rank == 0) {
    std::printf("[p2p_fused] PASS (0B/8B/64B/4KiB 0 errors, bench skipped)\n");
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
      "/tmp/minicomm_p2p_fused_" + std::to_string(static_cast<long>(::getpid())) + ".sock";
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
      std::fprintf(stderr, "[p2p_fused] rank %d failed (status=0x%x)\n", r, st);
      ++fails;
    }
  }
  return fails == 0 ? 0 : 1;
}
