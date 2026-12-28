#include "minicomm/bootstrap.hpp"
#include "minicomm/collective.cuh"
#include "minicomm/resources.hpp"

#include <cuda_runtime.h>
#include <nccl.h>
#include <sys/wait.h>
#include <unistd.h>

#include <algorithm>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>

namespace {

constexpr std::uint64_t kTimeoutNs = 5000000000ULL;
constexpr std::size_t kMaxP2pBytes = 64u << 20;   // 64 MiB
constexpr std::size_t kMaxA2aPeerBytes = 16u << 20;  // 16 MiB/peer (128 MiB/rank @ W=8)

#define CUDA_CHECK(expr)                                                               \
  do {                                                                                 \
    cudaError_t _e = (expr);                                                           \
    if (_e != cudaSuccess) {                                                           \
      std::fprintf(stderr, "[bench] CUDA error %d (%s) at %s:%d\n", int(_e),           \
                   cudaGetErrorString(_e), __FILE__, __LINE__);                        \
      std::exit(2);                                                                    \
    }                                                                                  \
  } while (0)

#define NCCL_CHECK(expr)                                                               \
  do {                                                                                 \
    ncclResult_t _r = (expr);                                                          \
    if (_r != ncclSuccess) {                                                           \
      std::fprintf(stderr, "[bench] NCCL error %d (%s) at %s:%d\n", int(_r),           \
                   ncclGetErrorString(_r), __FILE__, __LINE__);                        \
      std::exit(3);                                                                    \
    }                                                                                  \
  } while (0)

// --- P2P Kernels (2-GPU direct zero-copy put / get / LL16) ---
__global__ void p2p_put_kernel(void* __restrict__ remote_dst, const void* __restrict__ local_src,
                               std::size_t bytes) {
  minicomm::put_bytes(remote_dst, local_src, bytes,
                      blockIdx.x * blockDim.x + threadIdx.x, gridDim.x * blockDim.x);
}

__global__ void p2p_get_kernel(void* __restrict__ local_dst, const void* __restrict__ remote_src,
                               std::size_t bytes) {
  minicomm::get_bytes(local_dst, remote_src, bytes,
                      blockIdx.x * blockDim.x + threadIdx.x, gridDim.x * blockDim.x);
}

__global__ void p2p_signal_kernel(std::uint64_t* remote_sig, std::uint64_t val) {
  if (blockIdx.x == 0 && threadIdx.x == 0) minicomm::signal_sys(remote_sig, val);
}

__global__ void p2p_wait_kernel(const std::uint64_t* local_sig, std::uint64_t val,
                                std::uint64_t timeout_ns) {
  if (blockIdx.x == 0 && threadIdx.x == 0) minicomm::wait_sys(local_sig, val, timeout_ns);
}

__global__ void p2p_fused_put_kernel(minicomm::P2PChannel ch, std::size_t bytes,
                                     std::uint64_t seq) {
  minicomm::put_with_signal(ch, 0, 0, bytes, seq);
}

__global__ void p2p_ll_bidir_kernel(minicomm::LLPacket* remote_rx, minicomm::LLPacket* local_rx,
                                    std::uint64_t* remote_ack, const std::uint64_t* local_ack,
                                    const void* local_src, void* local_dst, std::size_t bytes,
                                    std::uint32_t flag, std::uint64_t round,
                                    std::uint64_t timeout_ns) {
  if (round > 1ULL && threadIdx.x == 0) {
    minicomm::wait_sys(local_ack, round - 1ULL, timeout_ns);
  }
  __syncthreads();
  minicomm::ll_put_packets(remote_rx, local_src, bytes, flag, threadIdx.x, blockDim.x);
  minicomm::ll_recv_packets(local_dst, local_rx, bytes, flag, threadIdx.x, blockDim.x, timeout_ns);
  __syncthreads();
  if (threadIdx.x == 0) {
    minicomm::signal_sys(remote_ack, round);
  }
}

__device__ __forceinline__ std::uint8_t verify_byte(int src, int dst, std::uint32_t salt,
                                                    std::size_t idx) {
  std::uint64_t x = (static_cast<std::uint64_t>(src) << 56) ^
                    (static_cast<std::uint64_t>(dst) << 48) ^
                    (static_cast<std::uint64_t>(salt) * 0x9E3779B97F4A7C15ULL) ^ idx;
  x ^= x >> 33;
  x *= 0xFF51AFD7ED558CCDULL;
  x ^= x >> 33;
  return static_cast<std::uint8_t>(x & 0xFFu);
}

__global__ void fill_verify_kernel(std::uint8_t* p, int me, int ws, std::size_t pb,
                                   std::uint32_t salt) {
  const std::size_t tot = static_cast<std::size_t>(ws) * pb;
  for (std::size_t i = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x; i < tot;
       i += static_cast<std::size_t>(gridDim.x) * blockDim.x) {
    p[i] = verify_byte(me, static_cast<int>(i / pb), salt, i % pb);
  }
}

__global__ void check_verify_kernel(const std::uint8_t* p, int me, int ws, std::size_t pb,
                                    std::uint32_t salt, int* errs) {
  const std::size_t tot = static_cast<std::size_t>(ws) * pb;
  int local_err = 0;
  for (std::size_t i = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x; i < tot;
       i += static_cast<std::size_t>(gridDim.x) * blockDim.x) {
    if (p[i] != verify_byte(static_cast<int>(i / pb), me, salt, i % pb)) ++local_err;
  }
  if (local_err > 0) atomicAdd(errs, local_err);
}

double max_rank_us(minicomm::Bootstrap& boot, double my_us) {
  double all_us[minicomm::kMaxRanks]{};
  boot.allgather(&my_us, all_us, sizeof(double));
  double m = 0.0;
  for (int r = 0; r < boot.world_size(); ++r) m = std::max(m, all_us[r]);
  return m;
}

template <typename LaunchFn>
double time_op_us(minicomm::Bootstrap& boot, cudaStream_t stream, int warmup, int iters,
                  bool use_graph, LaunchFn&& launch_fn) {
  if (!use_graph) {
    for (int i = 0; i < warmup; ++i) launch_fn(i);
    CUDA_CHECK(cudaStreamSynchronize(stream));
    boot.barrier();
    const auto t0 = std::chrono::steady_clock::now();
    for (int i = 0; i < iters; ++i) launch_fn(warmup + i);
    CUDA_CHECK(cudaStreamSynchronize(stream));
    const auto t1 = std::chrono::steady_clock::now();
    const double my_us = std::chrono::duration<double, std::micro>(t1 - t0).count() / iters;
    return max_rank_us(boot, my_us);
  }
  // Graph mode: capture a single op and replay `iters` times.
  for (int i = 0; i < warmup; ++i) launch_fn(i);
  CUDA_CHECK(cudaStreamSynchronize(stream));
  cudaGraph_t g = nullptr;
  cudaGraphExec_t ge = nullptr;
  CUDA_CHECK(cudaStreamBeginCapture(stream, cudaStreamCaptureModeGlobal));
  launch_fn(warmup);
  CUDA_CHECK(cudaStreamEndCapture(stream, &g));
  CUDA_CHECK(cudaGraphInstantiate(&ge, g, nullptr, nullptr, 0));
  for (int i = 0; i < warmup; ++i) CUDA_CHECK(cudaGraphLaunch(ge, stream));
  CUDA_CHECK(cudaStreamSynchronize(stream));
  boot.barrier();
  const auto t0 = std::chrono::steady_clock::now();
  for (int i = 0; i < iters; ++i) CUDA_CHECK(cudaGraphLaunch(ge, stream));
  CUDA_CHECK(cudaStreamSynchronize(stream));
  const auto t1 = std::chrono::steady_clock::now();
  CUDA_CHECK(cudaGraphExecDestroy(ge));
  CUDA_CHECK(cudaGraphDestroy(g));
  const double my_us = std::chrono::duration<double, std::micro>(t1 - t0).count() / iters;
  return max_rank_us(boot, my_us);
}

__global__ void fill_p2p_pattern_kernel(std::uint8_t* dst, std::size_t n, int rank) {
  for (std::size_t i = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x; i < n;
       i += static_cast<std::size_t>(gridDim.x) * blockDim.x) {
    dst[i] = static_cast<std::uint8_t>((static_cast<std::size_t>(rank) * 37u + i * 13u + 5u) & 0xFFu);
  }
}
__global__ void verify_p2p_pattern_kernel(const std::uint8_t* dst, std::size_t n, int peer, int* errs) {
  int bad = 0;
  for (std::size_t i = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x; i < n;
       i += static_cast<std::size_t>(gridDim.x) * blockDim.x) {
    if (dst[i] != static_cast<std::uint8_t>((static_cast<std::size_t>(peer) * 37u + i * 13u + 5u) & 0xFFu)) ++bad;
  }
  if (bad > 0) atomicAdd(errs, bad);
}

void bench_p2p_2gpu(int rank, minicomm::CommResources& res, minicomm::Bootstrap& boot,
                    ncclComm_t nccl_comm, cudaStream_t stream) {
  const int peer = 1 - rank;
  const int src_id = res.alloc_buffer(kMaxP2pBytes), dst_id = res.alloc_buffer(kMaxP2pBytes);
  const int ctrl_id = res.alloc_buffer(8 * sizeof(minicomm::SignalSlot));
  const int ll_id = res.alloc_buffer(minicomm::ll_buffer_bytes(16384));
  const auto src_v = res.buffer_view(src_id), dst_v = res.buffer_view(dst_id);
  const auto ctrl_v = res.buffer_view(ctrl_id), ll_v = res.buffer_view(ll_id);
  int* d_p2p_err = nullptr;
  CUDA_CHECK(cudaMalloc(&d_p2p_err, sizeof(int)));
  fill_p2p_pattern_kernel<<<64, 256, 0, stream>>>(static_cast<std::uint8_t*>(src_v.ptrs[rank]),
                                                  kMaxP2pBytes, rank);
  CUDA_CHECK(cudaMemsetAsync(dst_v.ptrs[rank], 0x00, kMaxP2pBytes, stream));
  CUDA_CHECK(cudaMemsetAsync(ctrl_v.ptrs[rank], 0x00, ctrl_v.bytes, stream));
  CUDA_CHECK(cudaMemsetAsync(ll_v.ptrs[rank], 0x00, ll_v.bytes, stream));
  CUDA_CHECK(cudaStreamSynchronize(stream));
  boot.barrier();
  auto poison_dst = [&](std::size_t bytes) {
    CUDA_CHECK(cudaMemsetAsync(dst_v.ptrs[rank], 0xA5, bytes, stream));
    CUDA_CHECK(cudaStreamSynchronize(stream));
    boot.barrier();
  };
  auto verify_p2p = [&](const char* tag, std::size_t bytes) {
    CUDA_CHECK(cudaMemsetAsync(d_p2p_err, 0, sizeof(int), stream));
    verify_p2p_pattern_kernel<<<64, 256, 0, stream>>>(
        static_cast<const std::uint8_t*>(dst_v.ptrs[rank]), bytes, peer, d_p2p_err);
    int h_err = 0;
    CUDA_CHECK(cudaMemcpyAsync(&h_err, d_p2p_err, sizeof(int), cudaMemcpyDeviceToHost, stream));
    CUDA_CHECK(cudaStreamSynchronize(stream));
    if (h_err != 0) {
      std::fprintf(stderr, "[bench] P2P %s FAIL rank=%d bytes=%zu errs=%d\n", tag, rank, bytes, h_err);
      std::exit(4);
    }
    boot.barrier();
  };

  auto* local_slots = static_cast<minicomm::SignalSlot*>(ctrl_v.ptrs[rank]);
  auto* remote_slots = static_cast<minicomm::SignalSlot*>(ctrl_v.ptrs[peer]);
  std::uint64_t sig_seq = 1;
  std::uint32_t ll_flag = 1;
  std::uint64_t ll_round = 1;

  const std::size_t sizes[] = {8, 64, 512, 4096, 16384, 65536, 1u << 20, 16u << 20, 64u << 20};
  if (rank == 0) {
    std::printf("\n=== P2P 2-GPU BIDIR (Eager) ===\n");
    std::printf("%-10s | %9s %9s | %9s %9s | %9s %9s | %9s\n", "Bytes", "NCCL us", "NCCL GB/s",
                "Put us", "Put GB/s", "Get us", "Get GB/s", "LL16 us");
  }

  for (std::size_t bytes : sizes) {
    const int warmup = (bytes <= 65536) ? 20 : 5;
    const int iters = (bytes <= 65536) ? 200 : 30;
    const int ctas = (bytes >= (1u << 20)) ? 64 : (bytes >= 65536 ? 16 : 4);

    // 1. NCCL Bidir Send+Recv (poison -> pre-verify -> time)
    auto run_nccl = [&]() {
      NCCL_CHECK(ncclGroupStart());
      NCCL_CHECK(ncclSend(src_v.ptrs[rank], bytes, ncclUint8, peer, nccl_comm, stream));
      NCCL_CHECK(ncclRecv(dst_v.ptrs[rank], bytes, ncclUint8, peer, nccl_comm, stream));
      NCCL_CHECK(ncclGroupEnd());
    };
    poison_dst(bytes);
    run_nccl();
    verify_p2p("NCCL-pre", bytes);
    const double nccl_us = time_op_us(boot, stream, warmup, iters, false, [&](int) { run_nccl(); });

    // 2. minicomm Put Bidir (poison -> pre-verify -> time)
    auto run_put = [&]() {
      const std::uint64_t seq = sig_seq++;
      if (bytes <= 4096) {
        minicomm::P2PChannel ch{src_v.ptrs[rank], dst_v.ptrs[peer], &local_slots[0].value,
                                &remote_slots[0].value, kMaxP2pBytes};
        p2p_fused_put_kernel<<<1, 256, 0, stream>>>(ch, bytes, seq);
      } else {
        p2p_put_kernel<<<ctas, 256, 0, stream>>>(dst_v.ptrs[peer], src_v.ptrs[rank], bytes);
        p2p_signal_kernel<<<1, 1, 0, stream>>>(&remote_slots[0].value, seq);
      }
      p2p_wait_kernel<<<1, 1, 0, stream>>>(&local_slots[0].value, seq, kTimeoutNs);
    };
    poison_dst(bytes);
    run_put();
    verify_p2p("Put-pre", bytes);
    const double put_us = time_op_us(boot, stream, warmup, iters, false, [&](int) { run_put(); });

    // 3. minicomm Get Bidir (poison -> pre-verify -> time)
    auto run_get = [&]() {
      const std::uint64_t seq = sig_seq++;
      p2p_get_kernel<<<ctas, 256, 0, stream>>>(dst_v.ptrs[rank], src_v.ptrs[peer], bytes);
      p2p_signal_kernel<<<1, 1, 0, stream>>>(&remote_slots[1].value, seq);
      p2p_wait_kernel<<<1, 1, 0, stream>>>(&local_slots[1].value, seq, kTimeoutNs);
    };
    poison_dst(bytes);
    run_get();
    verify_p2p("Get-pre", bytes);
    const double get_us = time_op_us(boot, stream, warmup, iters, false, [&](int) { run_get(); });

    // 4. minicomm LL16 Bidir (<= 16 KiB, poison -> pre-verify -> time)
    double ll_us = 0.0;
    if (bytes <= 16384) {
      auto run_ll = [&]() {
        const std::uint32_t f = ll_flag;
        ll_flag = minicomm::ll_next_flag(ll_flag);
        const std::uint64_t r = ll_round++;
        p2p_ll_bidir_kernel<<<1, 256, 0, stream>>>(
            static_cast<minicomm::LLPacket*>(ll_v.ptrs[peer]),
            static_cast<minicomm::LLPacket*>(ll_v.ptrs[rank]), &remote_slots[2].value,
            &local_slots[2].value, src_v.ptrs[rank], dst_v.ptrs[rank], bytes, f, r, kTimeoutNs);
      };
      poison_dst(bytes);
      run_ll();
      verify_p2p("LL16-pre", bytes);
      ll_us = time_op_us(boot, stream, warmup, iters, false, [&](int) { run_ll(); });
    }

    // Bidir total bytes moved across link = 2 * bytes
    const double bidir_gb = (2.0 * static_cast<double>(bytes)) / 1e9;
    if (rank == 0) {
      std::printf("%-10zu | %9.2f %9.1f | %9.2f %9.1f | %9.2f %9.1f | %9.2f\n", bytes, nccl_us,
                  bidir_gb / (nccl_us * 1e-6), put_us, bidir_gb / (put_us * 1e-6), get_us,
                  bidir_gb / (get_us * 1e-6), ll_us);
      std::fflush(stdout);
    }
  }
  CUDA_CHECK(cudaFree(d_p2p_err));
}

void bench_all_to_all(int rank, int world_size, minicomm::CommResources& res,
                      minicomm::Bootstrap& boot, ncclComm_t nccl_comm, cudaStream_t stream,
                      bool use_graph, void** out_ext_src) {
  const std::size_t io_bytes = static_cast<std::size_t>(world_size) * kMaxA2aPeerBytes;

  // Allocate with ncclMemAlloc + ncclCommRegister so NCCL runs in zero-copy UBR mode (fair
  // apples-to-apples comparison against minicomm DirectAllToAllChannel).
  void* d_src = nullptr;
  void* d_dst = nullptr;
  NCCL_CHECK(ncclMemAlloc(&d_src, io_bytes));
  NCCL_CHECK(ncclMemAlloc(&d_dst, io_bytes));
  *out_ext_src = d_src;
  void* reg_src = nullptr;
  void* reg_dst = nullptr;
  NCCL_CHECK(ncclCommRegister(nccl_comm, d_src, io_bytes, &reg_src));
  NCCL_CHECK(ncclCommRegister(nccl_comm, d_dst, io_bytes, &reg_dst));

  const int src_id = res.register_buffer(d_src, io_bytes);
  const int direct_ctrl_id = res.alloc_buffer(sizeof(minicomm::ChannelCtrl));
  const auto g = res.group();
  const auto src_mem = res.buffer_mem(src_id);
  const auto direct_ctrl = minicomm::make_peer_ctrl(g, res.buffer_mem(direct_ctrl_id));

  // Pre-benchmark full byte-for-byte verification on 16 MiB/peer for BOTH NCCL-UBR and Direct Pull.
  int* d_err = nullptr;
  CUDA_CHECK(cudaMalloc(&d_err, sizeof(int)));
  for (int check_mc = 0; check_mc <= 1; ++check_mc) {
    const std::uint32_t salt = check_mc ? 202u : 101u;
    fill_verify_kernel<<<64, 256, 0, stream>>>(static_cast<std::uint8_t*>(d_src), rank, world_size,
                                               kMaxA2aPeerBytes, salt);
    CUDA_CHECK(cudaMemsetAsync(d_dst, 0xA5, io_bytes, stream));
    CUDA_CHECK(cudaMemsetAsync(d_err, 0, sizeof(int), stream));
    if (!check_mc) {
      NCCL_CHECK(ncclGroupStart());
      for (int p = 0; p < world_size; ++p) {
        NCCL_CHECK(ncclSend(static_cast<const std::uint8_t*>(d_src) + p * kMaxA2aPeerBytes,
                            kMaxA2aPeerBytes, ncclUint8, p, nccl_comm, stream));
        NCCL_CHECK(ncclRecv(static_cast<std::uint8_t*>(d_dst) + p * kMaxA2aPeerBytes,
                            kMaxA2aPeerBytes, ncclUint8, p, nccl_comm, stream));
      }
      NCCL_CHECK(ncclGroupEnd());
    } else {
      minicomm::launch_all_to_all_direct(g, direct_ctrl, src_mem, d_dst, kMaxA2aPeerBytes, stream,
                                         kTimeoutNs, 24);
    }
    check_verify_kernel<<<64, 256, 0, stream>>>(static_cast<const std::uint8_t*>(d_dst), rank,
                                                world_size, kMaxA2aPeerBytes, salt, d_err);
    int h_err = -1;
    CUDA_CHECK(cudaStreamSynchronize(stream));
    CUDA_CHECK(cudaMemcpy(&h_err, d_err, sizeof(int), cudaMemcpyDeviceToHost));
    if (h_err != 0) {
      std::fprintf(stderr, "[bench] VERIFY FAIL mc=%d rank=%d errs=%d\n", check_mc, rank, h_err);
      std::exit(4);
    }
  }
  CUDA_CHECK(cudaFree(d_err));

  const std::size_t peer_sizes[] = {4096, 65536, 1u << 20, 16u << 20};
  if (rank == 0) {
    std::printf(
        "\n=== ALL-TO-ALL W=%d (%s, NCCL-reg vs Direct, verified 0 errs) ===\n",
        world_size, use_graph ? "CUDA Graph" : "Eager");
    std::printf("%-10s | %9s %9s | %9s %9s | %9s %9s | %10s\n", "PeerBytes", "NCCL us", "NCCL BW",
                "Cap24 us", "Cap24 BW", "Cap96 us", "Cap96 BW", "CTAs(24/96)");
  }

  for (std::size_t pb : peer_sizes) {
    const int warmup = (pb <= 65536) ? 20 : 5;
    const int iters = (pb <= 65536) ? 200 : 30;
    const int actual_24 = (pb <= minicomm::kDirectPullFusedMaxBytes)
                              ? 1
                              : (world_size * (24 / world_size));
    const int actual_96 =
        (pb <= minicomm::kDirectPullFusedMaxBytes)
            ? 1
            : (world_size * (((pb >= (1u << 20)) ? 96 : 32) / world_size));

    const double nccl_us = time_op_us(boot, stream, warmup, iters, use_graph, [&](int) {
      NCCL_CHECK(ncclGroupStart());
      for (int p = 0; p < world_size; ++p) {
        NCCL_CHECK(ncclSend(static_cast<const std::uint8_t*>(d_src) + p * pb, pb, ncclUint8, p,
                            nccl_comm, stream));
        NCCL_CHECK(ncclRecv(static_cast<std::uint8_t*>(d_dst) + p * pb, pb, ncclUint8, p,
                            nccl_comm, stream));
      }
      NCCL_CHECK(ncclGroupEnd());
    });

    const double mc24_us = time_op_us(boot, stream, warmup, iters, use_graph, [&](int) {
      minicomm::launch_all_to_all_direct(g, direct_ctrl, src_mem, d_dst, pb, stream, kTimeoutNs,
                                         24);
    });

    const double mc96_us = time_op_us(boot, stream, warmup, iters, use_graph, [&](int) {
      minicomm::launch_all_to_all_direct(g, direct_ctrl, src_mem, d_dst, pb, stream, kTimeoutNs,
                                         96);
    });

    const double remote_gb =
        static_cast<double>(world_size - 1) * static_cast<double>(pb) / 1e9;
    const double nccl_bw = remote_gb / (nccl_us * 1e-6);
    const double mc24_bw = remote_gb / (mc24_us * 1e-6);
    const double mc96_bw = remote_gb / (mc96_us * 1e-6);
    if (rank == 0) {
      std::printf("%-10zu | %9.2f %7.1fGB | %9.2f %7.1fGB | %9.2f %7.1fGB | %4d/%-4d\n", pb,
                  nccl_us, nccl_bw, mc24_us, mc24_bw, mc96_us, mc96_bw, actual_24, actual_96);
      std::fflush(stdout);
    }
  }

  NCCL_CHECK(ncclCommDeregister(nccl_comm, reg_dst));
  NCCL_CHECK(ncclCommDeregister(nccl_comm, reg_src));
  NCCL_CHECK(ncclMemFree(d_dst));
}

void run_rank(int rank, int world_size, int gpu_offset, const std::string& mode, bool use_graph,
              const std::string& uds_base) {
  minicomm::CommResources res;
  res.init(minicomm::ResourceConfig{rank, world_size, rank + gpu_offset, uds_base + "_res.sock",
                                    15000});

  minicomm::Bootstrap boot;
  boot.init(rank, world_size, uds_base + "_nccl.sock", 15000);

  ncclUniqueId my_id{};
  if (rank == 0) NCCL_CHECK(ncclGetUniqueId(&my_id));
  ncclUniqueId all_ids[minicomm::kMaxRanks]{};
  boot.allgather(&my_id, all_ids, sizeof(ncclUniqueId));

  ncclComm_t nccl_comm = nullptr;
  NCCL_CHECK(ncclCommInitRank(&nccl_comm, world_size, all_ids[0], rank));

  cudaStream_t stream = nullptr;
  CUDA_CHECK(cudaStreamCreate(&stream));

  if ((mode == "p2p" || mode == "all") && world_size == 2) {
    bench_p2p_2gpu(rank, res, boot, nccl_comm, stream);
  }
  void* ext_src = nullptr;
  if (mode == "a2a" || mode == "all") {
    bench_all_to_all(rank, world_size, res, boot, nccl_comm, stream, use_graph, &ext_src);
  }

  CUDA_CHECK(cudaStreamDestroy(stream));
  NCCL_CHECK(ncclCommDestroy(nccl_comm));
  boot.close();
  res.destroy();
  if (ext_src != nullptr) NCCL_CHECK(ncclMemFree(ext_src));
  std::exit(0);
}

bool parse_int_strict(const char* s, int* out) {
  if (s == nullptr || *s == '\0') return false;
  char* end = nullptr;
  const long v = std::strtol(s, &end, 10);
  if (*end != '\0' || v < 0 || v > 1000000) return false;
  *out = static_cast<int>(v);
  return true;
}

}  // namespace

int main(int argc, char** argv) {
  int world_size = 2;
  int gpu_offset = 0;
  std::string mode = "all";
  bool use_graph = false;
  for (int i = 1; i < argc; ++i) {
    if (std::strcmp(argv[i], "--world") == 0 && i + 1 < argc) {
      if (!parse_int_strict(argv[++i], &world_size)) {
        std::fprintf(stderr, "[bench] FATAL: invalid --world integer\n");
        return 1;
      }
    } else if (std::strcmp(argv[i], "--gpu-offset") == 0 && i + 1 < argc) {
      if (!parse_int_strict(argv[++i], &gpu_offset)) {
        std::fprintf(stderr, "[bench] FATAL: invalid --gpu-offset integer\n");
        return 1;
      }
    } else if (std::strcmp(argv[i], "--mode") == 0 && i + 1 < argc) {
      mode = argv[++i];
    } else if (std::strcmp(argv[i], "--graph") == 0 && i + 1 < argc) {
      int g = 0;
      if (!parse_int_strict(argv[++i], &g)) return 1;
      use_graph = (g != 0);
    }
  }
  if (world_size < 1 || world_size > minicomm::kMaxRanks || gpu_offset < 0 ||
      gpu_offset > minicomm::kMaxRanks - world_size) {
    std::fprintf(stderr, "[bench] FATAL: --world %d --gpu-offset %d out of range [1..%d]\n",
                 world_size, gpu_offset, minicomm::kMaxRanks);
    return 1;
  }
  const std::string uds_base =
      "/tmp/minicomm_bench_" + std::to_string(static_cast<long>(::getpid()));
  pid_t pids[minicomm::kMaxRanks]{};
  for (int r = 0; r < world_size; ++r) {
    const pid_t pid = ::fork();
    if (pid < 0) return 1;
    if (pid == 0) run_rank(r, world_size, gpu_offset, mode, use_graph, uds_base);
    pids[r] = pid;
  }
  int fails = 0;
  for (int r = 0; r < world_size; ++r) {
    int st = 0;
    if (::waitpid(pids[r], &st, 0) < 0 || !WIFEXITED(st) || WEXITSTATUS(st) != 0) {
      std::fprintf(stderr, "[bench] rank %d failed (status=0x%x)\n", r, st);
      ++fails;
    }
  }
  return fails == 0 ? 0 : 1;
}
