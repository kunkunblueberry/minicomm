#include "minicomm/ll.cuh"
#include "minicomm/resources.hpp"

#include <cuda_runtime.h>
#include <sys/wait.h>
#include <unistd.h>

#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <iterator>
#include <string>

namespace {

constexpr int kBlock = 256;
constexpr std::uint8_t kCanary = 0xA5u;
constexpr std::size_t kGuard = 2048;
constexpr std::size_t kMaxPayload = 65536;  // 64 KiB
constexpr std::size_t kScratchBytes = kMaxPayload + 2 * kGuard;
constexpr std::uint64_t kTimeoutNs = 5000000000ULL;

__device__ __forceinline__ std::uint8_t ll_pattern(std::size_t idx, std::uint32_t salt) {
  std::uint64_t x =
      static_cast<std::uint64_t>(idx) ^ (static_cast<std::uint64_t>(salt) * 0x9E3779B97F4A7C15ULL);
  x ^= x >> 33;
  x *= 0xFF51AFD7ED558CCDULL;
  x ^= x >> 33;
  const std::uint8_t v = static_cast<std::uint8_t>(x & 0xFFu);
  return (v == kCanary) ? static_cast<std::uint8_t>(v ^ 0x01u) : v;
}

__global__ void fill_bytes_kernel(std::uint8_t* dst, std::size_t bytes, std::uint32_t salt) {
  const std::size_t tid = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  const std::size_t stride = static_cast<std::size_t>(gridDim.x) * blockDim.x;
  for (std::size_t i = tid; i < bytes; i += stride) dst[i] = ll_pattern(i, salt);
}

__global__ void verify_bytes_kernel(const std::uint8_t* buf, std::size_t total_bytes,
                                    std::size_t dst_off, std::size_t bytes, std::uint32_t salt,
                                    int* out_errors) {
  const std::size_t tid = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  const std::size_t stride = static_cast<std::size_t>(gridDim.x) * blockDim.x;
  int local_err = 0;
  for (std::size_t i = tid; i < total_bytes; i += stride) {
    const std::uint8_t expected =
        (i >= dst_off && i < dst_off + bytes) ? ll_pattern(i - dst_off, salt) : kCanary;
    if (buf[i] != expected) ++local_err;
  }
  if (local_err > 0) atomicAdd(out_errors, local_err);
}

__global__ void ll_send_kernel(minicomm::LLPacket* remote_pkt, const void* src, std::size_t bytes,
                               std::uint32_t flag) {
  minicomm::ll_put_packets(remote_pkt, src, bytes, flag, blockIdx.x * blockDim.x + threadIdx.x,
                           gridDim.x * blockDim.x);
}

__global__ void ll_recv_kernel(void* dst, const minicomm::LLPacket* local_pkt, std::size_t bytes,
                               std::uint32_t flag) {
  minicomm::ll_recv_packets(dst, local_pkt, bytes, flag, blockIdx.x * blockDim.x + threadIdx.x,
                            gridDim.x * blockDim.x, kTimeoutNs);
}

__global__ void ll_clear_kernel(minicomm::LLPacket* buf, std::size_t num_pkts) {
  minicomm::ll_clear_packets(buf, num_pkts, blockIdx.x * blockDim.x + threadIdx.x,
                             gridDim.x * blockDim.x);
}

// Mutation check: corrupt flag2 in one packet -> ll_try_read_packet MUST reject it!
__global__ void ll_torn_packet_check_kernel(minicomm::LLPacket* pkt, std::uint32_t flag,
                                            int* out_accepted) {
  if (blockIdx.x != 0 || threadIdx.x != 0) return;
  minicomm::signal_sys(&pkt->lo, minicomm::ll_pack_half(0x12345678u, flag));
  minicomm::signal_sys(&pkt->hi, minicomm::ll_pack_half(0x9ABCDEF0u, flag ^ 1u));
  std::uint32_t d1 = 0, d2 = 0;
  *out_accepted = minicomm::ll_try_read_packet(pkt, flag, &d1, &d2) ? 1 : 0;
}

// Persistent single-CTA ping-pong timing LL16 vs Simple `put_with_signal` under identical
// `%globaltimer` boundaries (100 warmup + 500 timed rounds).
__global__ void bench_ll_vs_simple_kernel(minicomm::PeerBufferView ll_v,
                                          minicomm::PeerBufferView data_v,
                                          minicomm::PeerBufferView ctrl_v,
                                          void* local_src, void* local_dst,
                                          std::size_t bytes, int warmup, int iters,
                                          std::uint64_t* out_ll_ns, std::uint64_t* out_simple_ns) {
  const int rank = ll_v.rank;
  const int peer = 1 - rank;
  auto* my_ll = static_cast<minicomm::LLPacket*>(ll_v.ptrs[rank]);
  auto* peer_ll = static_cast<minicomm::LLPacket*>(ll_v.ptrs[peer]);

  // 1) LL16 ping-pong (single CTA)
  std::uint32_t flag = 1u;
  for (int r = 0; r < warmup; ++r) {
    if (rank == 0) {
      minicomm::ll_put_packets(peer_ll, local_src, bytes, flag, threadIdx.x, blockDim.x);
      minicomm::ll_recv_packets(local_dst, my_ll, bytes, flag, threadIdx.x, blockDim.x, kTimeoutNs);
    } else {
      minicomm::ll_recv_packets(local_dst, my_ll, bytes, flag, threadIdx.x, blockDim.x, kTimeoutNs);
      minicomm::ll_put_packets(peer_ll, local_src, bytes, flag, threadIdx.x, blockDim.x);
    }
    __syncthreads();
    flag = minicomm::ll_next_flag(flag);
  }
  const std::uint64_t lt0 = minicomm::globaltimer_ns();
  for (int r = 0; r < iters; ++r) {
    if (rank == 0) {
      minicomm::ll_put_packets(peer_ll, local_src, bytes, flag, threadIdx.x, blockDim.x);
      minicomm::ll_recv_packets(local_dst, my_ll, bytes, flag, threadIdx.x, blockDim.x, kTimeoutNs);
    } else {
      minicomm::ll_recv_packets(local_dst, my_ll, bytes, flag, threadIdx.x, blockDim.x, kTimeoutNs);
      minicomm::ll_put_packets(peer_ll, local_src, bytes, flag, threadIdx.x, blockDim.x);
    }
    __syncthreads();
    flag = minicomm::ll_next_flag(flag);
  }
  const std::uint64_t lt1 = minicomm::globaltimer_ns();

  // 2) Simple single-CTA `put_with_signal` ping-pong (identical CTA & payload)
  const minicomm::P2PChannel ch{
      data_v.ptrs[rank],
      data_v.ptrs[peer],
      &static_cast<minicomm::SignalSlot*>(ctrl_v.ptrs[rank])->value,
      &static_cast<minicomm::SignalSlot*>(ctrl_v.ptrs[peer])->value,
      data_v.bytes,
  };
  constexpr std::size_t kSrcOff = 0;
  constexpr std::size_t kRxOff = kMaxPayload;
  std::uint64_t seq = 0;
  for (int r = 0; r < warmup; ++r) {
    ++seq;
    if (rank == 0) {
      minicomm::put_with_signal(ch, kRxOff, kSrcOff, bytes, seq);
      minicomm::wait_signal_cta(ch, seq, kTimeoutNs);
    } else {
      minicomm::wait_signal_cta(ch, seq, kTimeoutNs);
      minicomm::put_with_signal(ch, kRxOff, kSrcOff, bytes, seq);
    }
  }
  const std::uint64_t st0 = minicomm::globaltimer_ns();
  for (int r = 0; r < iters; ++r) {
    ++seq;
    if (rank == 0) {
      minicomm::put_with_signal(ch, kRxOff, kSrcOff, bytes, seq);
      minicomm::wait_signal_cta(ch, seq, kTimeoutNs);
    } else {
      minicomm::wait_signal_cta(ch, seq, kTimeoutNs);
      minicomm::put_with_signal(ch, kRxOff, kSrcOff, bytes, seq);
    }
  }
  const std::uint64_t st1 = minicomm::globaltimer_ns();

  if (rank == 0 && threadIdx.x == 0) {
    *out_ll_ns = (lt1 - lt0);
    *out_simple_ns = (st1 - st0);
  }
}

void run_rank(int rank, const std::string& uds_path, bool run_bench) {
  minicomm::ResourceConfig cfg{rank, 2, rank, uds_path, 10000};
  minicomm::CommResources res;
  res.init(cfg);
  const int ll_id = res.alloc_buffer(minicomm::ll_buffer_bytes(kMaxPayload));
  const int data_id = res.alloc_buffer(2 * kMaxPayload);
  const int ctrl_id = res.alloc_buffer(sizeof(minicomm::SignalSlot));
  const minicomm::PeerBufferView ll_v = res.buffer_view(ll_id);
  const minicomm::PeerBufferView data_v = res.buffer_view(data_id);
  const minicomm::PeerBufferView ctrl_v = res.buffer_view(ctrl_id);

  cudaStream_t stream = nullptr;
  std::uint8_t* d_src = nullptr;
  std::uint8_t* d_dst = nullptr;
  int* d_errors = nullptr;
  std::uint64_t* d_times = nullptr;
  if (cudaStreamCreate(&stream) != cudaSuccess ||
      cudaMalloc(&d_src, kScratchBytes) != cudaSuccess ||
      cudaMalloc(&d_dst, kScratchBytes) != cudaSuccess ||
      cudaMalloc(&d_errors, sizeof(int)) != cudaSuccess ||
      cudaMalloc(&d_times, 2 * sizeof(std::uint64_t)) != cudaSuccess) {
    std::exit(2);
  }

  // 1. Torn-packet mutation check: corrupt flag2 -> MUST reject (accepted == 0).
  if (rank == 0) {
    if (cudaMemsetAsync(d_errors, 0xFF, sizeof(int), stream) != cudaSuccess) std::exit(3);
    ll_torn_packet_check_kernel<<<1, 1, 0, stream>>>(static_cast<minicomm::LLPacket*>(ll_v.ptrs[0]),
                                                     42u, d_errors);
    int accepted = -1;
    if (cudaStreamSynchronize(stream) != cudaSuccess ||
        cudaMemcpy(&accepted, d_errors, sizeof(int), cudaMemcpyDeviceToHost) != cudaSuccess ||
        accepted != 0) {
      std::fprintf(stderr, "[ll] torn packet mutation check FAILED (accepted=%d)\n", accepted);
      std::exit(4);
    }
    ll_clear_kernel<<<1, 1, 0, stream>>>(static_cast<minicomm::LLPacket*>(ll_v.ptrs[0]), 1);
    if (cudaStreamSynchronize(stream) != cudaSuccess) std::exit(4);
  }
  res.barrier();

  // 2. Variable-length + aligned & unaligned paths + 0xA5 canary + 32-bit wrap-around.
  //    Pre-seeds Long flag=1u so stale tail packets hold flag=1 before wrap-around; without
  //    ll_clear_packets, wrapping back to flag=1u would read stale tail data!
  struct Case {
    std::size_t bytes;
    std::uint32_t flag;
    std::size_t align_off;
    bool clear_before;
  };
  const Case cases[] = {
      {0, 1u, 0, false},
      {kMaxPayload, 1u, 0, false},        // Pre-seed Long with flag=1u (aligned 4B fast path!)
      {1, 2u, 1, false},
      {7, 3u, 1, false},
      {8, 4u, 0, false},
      {9, 5u, 1, false},
      {15, 6u, 1, false},
      {4095, 7u, 1, false},
      {4096, 8u, 0, false},
      {13, 0xFFFFFFFEu, 1, false},        // Short near 32-bit wrap (stale flag=1 tail stays!)
      {13, 0xFFFFFFFFu, 1, false},        // Short at 0xFFFFFFFF
      {kMaxPayload, minicomm::ll_next_flag(0xFFFFFFFFu), 0, true},  // Clear -> wrap to flag=1 Long
  };

  std::uint32_t salt = 1;
  for (const Case& c : cases) {
    if (c.clear_before) {
      ll_clear_kernel<<<16, kBlock, 0, stream>>>(
          static_cast<minicomm::LLPacket*>(ll_v.ptrs[rank]),
          minicomm::ll_packet_count(kMaxPayload));
    }
    const std::size_t io_off = kGuard + c.align_off;
    if (cudaMemsetAsync(d_dst, kCanary, kScratchBytes, stream) != cudaSuccess ||
        cudaMemsetAsync(d_errors, 0, sizeof(int), stream) != cudaSuccess) {
      std::exit(5);
    }
    if (rank == 0 && c.bytes > 0) {
      fill_bytes_kernel<<<16, kBlock, 0, stream>>>(d_src + io_off, c.bytes, salt);
    }
    if (cudaStreamSynchronize(stream) != cudaSuccess) std::exit(5);
    res.barrier();

    if (rank == 0) {
      ll_send_kernel<<<16, kBlock, 0, stream>>>(static_cast<minicomm::LLPacket*>(ll_v.ptrs[1]),
                                                d_src + io_off, c.bytes, c.flag);
    } else {
      ll_recv_kernel<<<16, kBlock, 0, stream>>>(d_dst + io_off,
                                                static_cast<const minicomm::LLPacket*>(ll_v.ptrs[1]),
                                                c.bytes, c.flag);
      verify_bytes_kernel<<<16, kBlock, 0, stream>>>(d_dst, kScratchBytes, io_off, c.bytes, salt,
                                                     d_errors);
    }
    if (cudaGetLastError() != cudaSuccess || cudaStreamSynchronize(stream) != cudaSuccess) {
      std::exit(6);
    }
    if (rank == 1) {
      int h_err = -1;
      if (cudaMemcpy(&h_err, d_errors, sizeof(int), cudaMemcpyDeviceToHost) != cudaSuccess ||
          h_err != 0) {
        std::fprintf(stderr, "[ll] FAIL bytes=%zu flag=0x%x errs=%d\n", c.bytes, c.flag, h_err);
        std::exit(7);
      }
    }
    res.barrier();
    ++salt;
  }

  // 3. Crossover sweep: LL16 vs Simple `put_with_signal` on 8B..64KiB.
  if (run_bench) {
    const std::size_t sweep[] = {8, 64, 512, 2048, 4096, 8192, 16384, 32768, 65536};
    constexpr int kWarmup = 100;
    constexpr int kIters = 500;
    if (rank == 0) std::printf("[ll] crossover (half-RTT us, LL16 vs Simple):");
    for (std::size_t sz : sweep) {
      ll_clear_kernel<<<16, kBlock, 0, stream>>>(
          static_cast<minicomm::LLPacket*>(ll_v.ptrs[rank]),
          minicomm::ll_packet_count(kMaxPayload));
      if (cudaMemsetAsync(ctrl_v.ptrs[rank], 0, sizeof(minicomm::SignalSlot), stream) !=
              cudaSuccess ||
          cudaStreamSynchronize(stream) != cudaSuccess) {
        std::exit(8);
      }
      res.barrier();

      minicomm::freeze_runtime();
      const minicomm::WrapStats wb = minicomm::wrap_stats();
      bench_ll_vs_simple_kernel<<<1, kBlock, 0, stream>>>(ll_v, data_v, ctrl_v, d_src, d_dst, sz,
                                                          kWarmup, kIters, &d_times[0],
                                                          &d_times[1]);
      const minicomm::WrapStats wa = minicomm::wrap_stats();
      minicomm::reset_runtime_freeze_for_test();
      if (std::memcmp(&wb, &wa, sizeof(wb)) != 0 || cudaStreamSynchronize(stream) != cudaSuccess) {
        std::exit(8);
      }
      res.barrier();

      if (rank == 0) {
        std::uint64_t h_times[2]{0, 0};
        if (cudaMemcpy(h_times, d_times, sizeof(h_times), cudaMemcpyDeviceToHost) != cudaSuccess) {
          std::exit(9);
        }
        const double ll_us = static_cast<double>(h_times[0]) / (2.0 * kIters * 1000.0);
        const double sp_us = static_cast<double>(h_times[1]) / (2.0 * kIters * 1000.0);
        std::printf(" %zuB=%.2f/%.2f", sz, ll_us, sp_us);
      }
    }
    if (rank == 0) {
      std::printf("\n[ll] PASS (%zu cases + torn-flag2 reject + 32b wrap 0 errors)\n",
                  std::size(cases));
      std::fflush(stdout);
    }
  } else if (rank == 0) {
    std::printf("[ll] PASS (%zu cases + torn-flag2 reject + 32b wrap 0 errors, bench skipped)\n",
                std::size(cases));
    std::fflush(stdout);
  }

  cudaFree(d_times);
  cudaFree(d_errors);
  cudaFree(d_dst);
  cudaFree(d_src);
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
      "/tmp/minicomm_ll_" + std::to_string(static_cast<long>(::getpid())) + ".sock";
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
      std::fprintf(stderr, "[ll] rank %d failed (status=0x%x)\n", r, st);
      ++fails;
    }
  }
  return fails == 0 ? 0 : 1;
}
