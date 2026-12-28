#pragma once

#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>

#if defined(__CUDACC__)
#include <cuda_bf16.h>
#endif

#include "minicomm/channel.cuh"

namespace minicomm {

inline constexpr std::size_t kAllReduce1ShotFusedMaxBytes = 8192;     // 8 KiB single-CTA fused cap
inline constexpr std::size_t kAllReduce2StepMinBytes = 1048576;       // 1 MiB 1-shot -> 2-step (W>2)

#if defined(__CUDACC__)

__device__ __forceinline__ void allreduce_ready_cta(const CommGroup& g, const PeerCtrl& ctrl,
                                                    std::uint64_t timeout_ns) {
  ChannelCtrl* local_ctrl = ctrl.ptrs[g.rank];
  if (local_ctrl->gpu_seq.value == ~0ULL) __trap();
  const std::uint64_t e = local_ctrl->gpu_seq.value + 1ULL;
  const int s = ctrl_slot_index(e, ctrl.depth);
  const int r = static_cast<int>(threadIdx.x);
  if (g.world_size > 1 && r < g.world_size && r != g.rank) {
    signal_sys(&ctrl.ptrs[r]->ready[s][g.rank].value, e);
    wait_sys(&local_ctrl->ready[s][r].value, e, timeout_ns);
  }
}

__device__ __forceinline__ void allreduce_ack_cta(const CommGroup& g, const PeerCtrl& ctrl,
                                                  std::uint64_t timeout_ns) {
  ChannelCtrl* local_ctrl = ctrl.ptrs[g.rank];
  if (local_ctrl->gpu_seq.value == ~0ULL) __trap();
  const std::uint64_t e = local_ctrl->gpu_seq.value + 1ULL;
  const int s = ctrl_slot_index(e, ctrl.depth);
  const int r = static_cast<int>(threadIdx.x);
  if (g.world_size > 1 && r < g.world_size && r != g.rank) {
    signal_sys(&ctrl.ptrs[r]->ack[s][g.rank].value, e);
    wait_sys(&local_ctrl->ack[s][r].value, e, timeout_ns);
  }
  __syncthreads();
  if (threadIdx.x == 0) local_ctrl->gpu_seq.value = e;
}
__global__ inline void allreduce_ready_kernel(CommGroup g, PeerCtrl ctrl, std::uint64_t timeout_ns) {
  if (blockIdx.x == 0) allreduce_ready_cta(g, ctrl, timeout_ns);
}
__global__ inline void allreduce_ack_kernel(CommGroup g, PeerCtrl ctrl, std::uint64_t timeout_ns) {
  if (blockIdx.x == 0) allreduce_ack_cta(g, ctrl, timeout_ns);
}

// Partition `count` elements into W 16B-aligned slices by ceiling vector groups `V = 16/sizeof(T)`.
template <typename T>
__host__ __device__ __forceinline__ void allreduce_slice_bounds(std::size_t count, int rank,
                                                                int world_size,
                                                                std::size_t* out_start,
                                                                std::size_t* out_len) {
  constexpr std::size_t kV = 16u / sizeof(T);
  const std::size_t total_g = (count + kV - 1u) / kV;
  const std::size_t ws = static_cast<std::size_t>(world_size);
  const std::size_t ur = static_cast<std::size_t>(rank);
  const std::size_t base = total_g / ws;
  const std::size_t rem = total_g % ws;
  const std::size_t g_cnt = base + (ur < rem ? 1u : 0u);
  const std::size_t g_start = ur * base + (ur < rem ? ur : rem);
  const std::size_t s = g_start * kV;
  if (s >= count || g_cnt == 0u) { *out_start = count; *out_len = 0u; return; }
  const std::size_t avail = count - s, want = g_cnt * kV;
  *out_start = s; *out_len = (want < avail) ? want : avail;
}

__device__ __forceinline__ void accum_fp32_vec4(float acc[4], const uint4& raw) {
  float f[4];
  std::memcpy(f, &raw, sizeof(f));
  acc[0] += f[0];
  acc[1] += f[1];
  acc[2] += f[2];
  acc[3] += f[3];
}

__device__ __forceinline__ uint4 pack_fp32_vec4(const float acc[4]) {
  uint4 out{};
  std::memcpy(&out, acc, sizeof(out));
  return out;
}

__device__ __forceinline__ void accum_bf16_vec8(float acc[8], const uint4& raw) {
  __nv_bfloat162 b2[4];
  std::memcpy(b2, &raw, sizeof(b2));
#pragma unroll
  for (int j = 0; j < 4; ++j) {
    const float2 f2 = __bfloat1622float2(b2[j]);
    acc[j * 2] += f2.x;
    acc[j * 2 + 1] += f2.y;
  }
}

__device__ __forceinline__ uint4 pack_bf16_vec8(const float acc[8]) {
  __nv_bfloat162 ob2[4];
#pragma unroll
  for (int j = 0; j < 4; ++j) {
    ob2[j] = __float22bfloat162_rn(make_float2(acc[j * 2], acc[j * 2 + 1]));
  }
  uint4 out{};
  std::memcpy(&out, ob2, sizeof(out));
  return out;
}

// Deterministic rank-order (0..W-1) FP32 accumulation of `[src_elem_off, src_elem_off + count)`
// from every peer into `dst[0..count)`. When `kUnroll4` is true, issues 4 independent 16B loads
// per thread per peer before accumulating to saturate NVLink latency at low CTA counts.
template <typename T, bool kUnroll4 = true>
__device__ __forceinline__ void allreduce_reduce_range(const CommGroup& g, const PeerMem& src,
                                                       std::size_t src_elem_off,
                                                       void* __restrict__ dst, std::size_t count,
                                                       std::size_t tid, std::size_t nthreads) {
  if (count == 0) return;
  constexpr std::size_t kV = 16u / sizeof(T);
  const int ws = g.world_size;
  const bool vec_aligned = ((src_elem_off % kV) == 0u);

  if (vec_aligned) {
    const std::size_t full_g = count / kV;
    const std::size_t tail = count % kV;
    const std::size_t src_g_off = src_elem_off / kV;
    auto* __restrict__ dst4 = static_cast<uint4*>(dst);
    std::size_t idx = tid;
    if constexpr (kUnroll4) {
      const std::size_t s2 = nthreads * 2u;
      const std::size_t s3 = nthreads * 3u;
      const std::size_t s4_step = nthreads * 4u;
      const std::size_t limit4 = (full_g > s3) ? (full_g - s3) : 0u;
      for (; idx < limit4; idx += s4_step) {
        if constexpr (sizeof(T) == 4) {
          float acc0[4] = {}, acc1[4] = {}, acc2[4] = {}, acc3[4] = {};
          for (int r = 0; r < ws; ++r) {
            const auto* __restrict__ src4 = static_cast<const uint4*>(src.ptrs[r]) + src_g_off;
            const uint4 raw0 = src4[idx];
            const uint4 raw1 = src4[idx + nthreads];
            const uint4 raw2 = src4[idx + s2];
            const uint4 raw3 = src4[idx + s3];
            accum_fp32_vec4(acc0, raw0);
            accum_fp32_vec4(acc1, raw1);
            accum_fp32_vec4(acc2, raw2);
            accum_fp32_vec4(acc3, raw3);
          }
          dst4[idx] = pack_fp32_vec4(acc0);
          dst4[idx + nthreads] = pack_fp32_vec4(acc1);
          dst4[idx + s2] = pack_fp32_vec4(acc2);
          dst4[idx + s3] = pack_fp32_vec4(acc3);
        } else {
          float acc0[8] = {}, acc1[8] = {}, acc2[8] = {}, acc3[8] = {};
          for (int r = 0; r < ws; ++r) {
            const auto* __restrict__ src4 = static_cast<const uint4*>(src.ptrs[r]) + src_g_off;
            const uint4 raw0 = src4[idx];
            const uint4 raw1 = src4[idx + nthreads];
            const uint4 raw2 = src4[idx + s2];
            const uint4 raw3 = src4[idx + s3];
            accum_bf16_vec8(acc0, raw0);
            accum_bf16_vec8(acc1, raw1);
            accum_bf16_vec8(acc2, raw2);
            accum_bf16_vec8(acc3, raw3);
          }
          dst4[idx] = pack_bf16_vec8(acc0);
          dst4[idx + nthreads] = pack_bf16_vec8(acc1);
          dst4[idx + s2] = pack_bf16_vec8(acc2);
          dst4[idx + s3] = pack_bf16_vec8(acc3);
        }
      }
    }
    for (; idx < full_g; idx += nthreads) {
      if constexpr (sizeof(T) == 4) {
        float acc[4] = {};
        for (int r = 0; r < ws; ++r) {
          accum_fp32_vec4(acc, static_cast<const uint4*>(src.ptrs[r])[src_g_off + idx]);
        }
        dst4[idx] = pack_fp32_vec4(acc);
      } else {
        float acc[8] = {};
        for (int r = 0; r < ws; ++r) {
          accum_bf16_vec8(acc, static_cast<const uint4*>(src.ptrs[r])[src_g_off + idx]);
        }
        dst4[idx] = pack_bf16_vec8(acc);
      }
    }
    if (tail > 0 && tid == 0) {
      const std::size_t base = full_g * kV;
      auto* __restrict__ dst_t = static_cast<T*>(dst);
      for (std::size_t k = 0; k < tail; ++k) {
        float acc = 0.0f;
        for (int r = 0; r < ws; ++r) {
          const auto* src_t = static_cast<const T*>(src.ptrs[r]);
          if constexpr (sizeof(T) == 4) acc += src_t[src_elem_off + base + k];
          else acc += __bfloat162float(src_t[src_elem_off + base + k]);
        }
        if constexpr (sizeof(T) == 4) dst_t[base + k] = acc;
        else dst_t[base + k] = __float2bfloat16_rn(acc);
      }
    }
    return;
  }

  // Scalar fallback when `src_elem_off` is not 16B-aligned (e.g. standalone ReduceScatter odd recv_count).
  auto* __restrict__ dst_t = static_cast<T*>(dst);
  for (std::size_t i = tid; i < count; i += nthreads) {
    float acc = 0.0f;
    for (int r = 0; r < ws; ++r) {
      const auto* src_t = static_cast<const T*>(src.ptrs[r]);
      if constexpr (sizeof(T) == 4) acc += src_t[src_elem_off + i];
      else acc += __bfloat162float(src_t[src_elem_off + i]);
    }
    if constexpr (sizeof(T) == 4) dst_t[i] = acc;
    else dst_t[i] = __float2bfloat16_rn(acc);
  }
}

template <typename T>
__global__ inline void allreduce_1shot_fused_kernel(CommGroup g, PeerCtrl ctrl, PeerMem src,
                                                    void* __restrict__ dst, std::size_t count,
                                                    std::uint64_t timeout_ns) {
  if (gridDim.x != 1 || gridDim.y != 1 || gridDim.z != 1 || blockDim.y != 1 || blockDim.z != 1 ||
      static_cast<int>(blockDim.x) < g.world_size) {
    __trap();
  }
  allreduce_ready_cta(g, ctrl, timeout_ns);
  __syncthreads();
  allreduce_reduce_range<T, false>(g, src, 0u, dst, count, threadIdx.x, blockDim.x);
  __syncthreads();
  allreduce_ack_cta(g, ctrl, timeout_ns);
}

template <typename T>
__global__ inline void allreduce_reduce_range_kernel(CommGroup g, PeerMem src,
                                                     std::size_t src_elem_off,
                                                     void* __restrict__ dst, std::size_t count) {
  const std::size_t tid = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  const std::size_t nthreads = static_cast<std::size_t>(gridDim.x) * blockDim.x;
  allreduce_reduce_range<T>(g, src, src_elem_off, dst, count, tid, nthreads);
}

template <typename T>
__global__ inline void allreduce_2step_ag_kernel(CommGroup g, PeerMem dst_ipc, std::size_t count) {
  const int ws = g.world_size;
  if (ws <= 1 || count == 0) return;
  const int me = g.rank;
  const int peers = ws - 1;
  auto* local_base = static_cast<std::uint8_t*>(dst_ipc.ptrs[me]);
  if (static_cast<int>(gridDim.x) >= peers) {
    const int ctas_per = static_cast<int>(gridDim.x) / peers;
    const int idx = static_cast<int>(blockIdx.x) / ctas_per;
    if (idx >= peers) return;
    const int r = (me + 1 + idx) % ws;
    std::size_t st = 0, len = 0;
    allreduce_slice_bounds<T>(count, r, ws, &st, &len);
    const std::size_t byte_off = st * sizeof(T);
    const std::size_t byte_len = len * sizeof(T);
    const std::uint32_t tid = static_cast<std::uint32_t>(blockIdx.x % ctas_per) * blockDim.x +
                              threadIdx.x;
    const std::uint32_t nthreads = static_cast<std::uint32_t>(ctas_per) * blockDim.x;
    get_bytes(local_base + byte_off, static_cast<const std::uint8_t*>(dst_ipc.ptrs[r]) + byte_off,
              byte_len, tid, nthreads);
  } else {
    for (int idx = static_cast<int>(blockIdx.x); idx < peers; idx += static_cast<int>(gridDim.x)) {
      const int r = (me + 1 + idx) % ws;
      std::size_t st = 0, len = 0;
      allreduce_slice_bounds<T>(count, r, ws, &st, &len);
      const std::size_t byte_off = st * sizeof(T);
      const std::size_t byte_len = len * sizeof(T);
      get_bytes(local_base + byte_off, static_cast<const std::uint8_t*>(dst_ipc.ptrs[r]) + byte_off,
                byte_len, threadIdx.x, blockDim.x);
    }
  }
}

__global__ inline void allgather_pull_kernel(CommGroup g, PeerMem src, void* __restrict__ dst,
                                             std::size_t send_bytes) {
  if (send_bytes == 0) return;
  const int ws = g.world_size;
  const int me = g.rank;
  auto* dst_base = static_cast<std::uint8_t*>(dst);
  if (static_cast<int>(gridDim.x) >= ws) {
    const int ctas_per = static_cast<int>(gridDim.x) / ws;
    const int step = static_cast<int>(blockIdx.x) / ctas_per;
    if (step >= ws) return;
    const int r = (me + step) % ws;
    const std::uint32_t tid = static_cast<std::uint32_t>(blockIdx.x % ctas_per) * blockDim.x +
                              threadIdx.x;
    const std::uint32_t nthreads = static_cast<std::uint32_t>(ctas_per) * blockDim.x;
    get_bytes(dst_base + static_cast<std::size_t>(r) * send_bytes, src.ptrs[r], send_bytes, tid,
              nthreads);
  } else {
    for (int step = static_cast<int>(blockIdx.x); step < ws; step += static_cast<int>(gridDim.x)) {
      const int r = (me + step) % ws;
      get_bytes(dst_base + static_cast<std::size_t>(r) * send_bytes, src.ptrs[r], send_bytes,
                threadIdx.x, blockDim.x);
    }
  }
}

inline void validate_ipc_pairwise(const CommGroup& g, const PeerCtrl& ctrl, const PeerMem& mem,
                                  std::size_t min_bytes, std::size_t align_mask) noexcept {
  validate_peer_mem_disjoint_ctrl(g, mem, ctrl, min_bytes, align_mask);
  for (int r = 0; r < g.world_size; ++r) {
    const std::uintptr_t m_lo = reinterpret_cast<std::uintptr_t>(mem.ptrs[r]);
    const std::uintptr_t c_lo = reinterpret_cast<std::uintptr_t>(ctrl.ptrs[r]);
    if (m_lo + mem.bytes < m_lo || c_lo + ctrl.bytes < c_lo) {
      std::fprintf(stderr, "[minicomm][allreduce] FATAL IPC address wraparound\n");
      std::fflush(stderr);
      std::abort();
    }
    for (int r2 = 0; r2 < g.world_size; ++r2) {
      const std::uintptr_t c2_lo = reinterpret_cast<std::uintptr_t>(ctrl.ptrs[r2]);
      if (m_lo < c2_lo + ctrl.bytes && c2_lo < m_lo + mem.bytes) {
        std::fprintf(stderr, "[minicomm][allreduce] FATAL PeerMem overlaps peer ctrl\n");
        std::fflush(stderr);
        std::abort();
      }
    }
  }
}

inline void validate_local_dst_disjoint(const CommGroup& g, const PeerCtrl& ctrl,
                                        const PeerMem& src, void* dst, std::size_t dst_bytes,
                                        std::size_t align_mask) noexcept {
  if (dst_bytes == 0) return;
  const std::uintptr_t d_lo = reinterpret_cast<std::uintptr_t>(dst);
  const std::uintptr_t d_hi = d_lo + dst_bytes;
  if (dst == nullptr || (d_lo & align_mask) != 0u || d_hi < d_lo) {
    std::fprintf(stderr, "[minicomm][allreduce] FATAL invalid/misaligned dst\n");
    std::fflush(stderr);
    std::abort();
  }
  for (int r = 0; r < g.world_size; ++r) {
    const std::uintptr_t s_lo = reinterpret_cast<std::uintptr_t>(src.ptrs[r]);
    const std::uintptr_t c_lo = reinterpret_cast<std::uintptr_t>(ctrl.ptrs[r]);
    if ((d_lo < s_lo + src.bytes && s_lo < d_hi) || (d_lo < c_lo + ctrl.bytes && c_lo < d_hi)) {
      std::fprintf(stderr, "[minicomm][allreduce] FATAL dst overlaps src or ctrl\n");
      std::fflush(stderr);
      std::abort();
    }
  }
}

inline int resolve_max_ctas(int max_ctas) noexcept {
  if (max_ctas < 0 || max_ctas > 65535) {
    std::fprintf(stderr, "[minicomm][allreduce] FATAL invalid max_ctas=%d\n", max_ctas);
    std::fflush(stderr);
    std::abort();
  }
  return (max_ctas == 0) ? 32 : max_ctas;
}

template <typename T>
inline void launch_allreduce_1shot_impl(const CommGroup& g, const PeerCtrl& ctrl,
                                        const PeerMem& src, void* dst, std::size_t count,
                                        cudaStream_t stream, int max_ctas,
                                        std::uint64_t timeout_ns) {
  const int eff_ctas = resolve_max_ctas(max_ctas);
  if (!valid_group(g) || count > (static_cast<std::size_t>(-1) / sizeof(T))) {
    std::fprintf(stderr, "[minicomm][allreduce] FATAL invalid group or count overflow\n");
    std::fflush(stderr);
    std::abort();
  }
  const std::size_t bytes = count * sizeof(T);
  validate_ipc_pairwise(g, ctrl, src, bytes, 15u);
  validate_local_dst_disjoint(g, ctrl, src, dst, bytes, 15u);

  if (bytes <= kAllReduce1ShotFusedMaxBytes || eff_ctas == 1) {
    allreduce_1shot_fused_kernel<T><<<1, 256, 0, stream>>>(g, ctrl, src, dst, count, timeout_ns);
    return;
  }
  constexpr std::size_t kV = 16u / sizeof(T);
  const std::size_t threads = (bytes >= 524288u) ? 512u : 256u;
  const std::size_t need = ((count + kV - 1u) / kV + (threads - 1u)) / threads;
  const int grid = (need < static_cast<std::size_t>(eff_ctas)) ? static_cast<int>(need) : eff_ctas;
  if (g.world_size > 1) allreduce_ready_kernel<<<1, 32, 0, stream>>>(g, ctrl, timeout_ns);
  allreduce_reduce_range_kernel<T><<<grid, static_cast<unsigned>(threads), 0, stream>>>(
      g, src, 0u, dst, count);
  allreduce_ack_kernel<<<1, 32, 0, stream>>>(g, ctrl, timeout_ns);
}

template <typename T>
inline void launch_reduce_scatter_impl(const CommGroup& g, const PeerCtrl& ctrl, const PeerMem& src,
                                       void* dst, std::size_t recv_count, cudaStream_t stream,
                                       int max_ctas, std::uint64_t timeout_ns) {
  const int eff_ctas = resolve_max_ctas(max_ctas);
  if (!valid_group(g) ||
      recv_count > (static_cast<std::size_t>(-1) / (sizeof(T) * static_cast<std::size_t>(g.world_size)))) {
    std::fprintf(stderr, "[minicomm][reduce_scatter] FATAL invalid group or recv_count overflow\n");
    std::fflush(stderr);
    std::abort();
  }
  const std::size_t recv_bytes = recv_count * sizeof(T);
  const std::size_t src_bytes = recv_bytes * static_cast<std::size_t>(g.world_size);
  validate_ipc_pairwise(g, ctrl, src, src_bytes, 15u);
  validate_local_dst_disjoint(g, ctrl, src, dst, recv_bytes, 15u);

  if (g.world_size > 1) allreduce_ready_kernel<<<1, 32, 0, stream>>>(g, ctrl, timeout_ns);
  if (recv_count > 0) {
    constexpr std::size_t kV = 16u / sizeof(T);
    const std::size_t threads = (recv_bytes >= 524288u) ? 512u : 256u;
    const std::size_t need = ((recv_count + kV - 1u) / kV + (threads - 1u)) / threads;
    const int grid = (need < static_cast<std::size_t>(eff_ctas)) ? static_cast<int>(need) : eff_ctas;
    allreduce_reduce_range_kernel<T><<<grid, static_cast<unsigned>(threads), 0, stream>>>(
        g, src, static_cast<std::size_t>(g.rank) * recv_count, dst, recv_count);
  }
  allreduce_ack_kernel<<<1, 32, 0, stream>>>(g, ctrl, timeout_ns);
}

inline void launch_all_gather(const CommGroup& g, const PeerCtrl& ctrl, const PeerMem& src,
                              void* dst, std::size_t send_bytes, cudaStream_t stream,
                              int max_ctas = 0, std::uint64_t timeout_ns = 5000000000ULL) {
  const int eff_ctas = resolve_max_ctas(max_ctas);
  if (!valid_group(g) || send_bytes > (static_cast<std::size_t>(-1) / static_cast<std::size_t>(g.world_size))) {
    std::fprintf(stderr, "[minicomm][all_gather] FATAL invalid group or send_bytes overflow\n");
    std::fflush(stderr);
    std::abort();
  }
  const std::size_t total_dst = send_bytes * static_cast<std::size_t>(g.world_size);
  validate_ipc_pairwise(g, ctrl, src, send_bytes, 0u);
  validate_local_dst_disjoint(g, ctrl, src, dst, total_dst, 0u);

  if (g.world_size > 1) allreduce_ready_kernel<<<1, 32, 0, stream>>>(g, ctrl, timeout_ns);
  if (send_bytes > 0) {
    allgather_pull_kernel<<<eff_ctas, 256, 0, stream>>>(g, src, dst, send_bytes);
  }
  allreduce_ack_kernel<<<1, 32, 0, stream>>>(g, ctrl, timeout_ns);
}

inline void validate_src_dst_ipc(const CommGroup& g, const PeerCtrl& ctrl, const PeerMem& src,
                                 const PeerMem& dst, std::size_t min_bytes) noexcept {
  validate_ipc_pairwise(g, ctrl, src, min_bytes, 15u);
  validate_ipc_pairwise(g, ctrl, dst, min_bytes, 15u);
  for (int r1 = 0; r1 < g.world_size; ++r1) {
    const std::uintptr_t s_lo = reinterpret_cast<std::uintptr_t>(src.ptrs[r1]);
    const std::uintptr_t d1_lo = reinterpret_cast<std::uintptr_t>(dst.ptrs[r1]);
    for (int r2 = 0; r2 < g.world_size; ++r2) {
      const std::uintptr_t d2_lo = reinterpret_cast<std::uintptr_t>(dst.ptrs[r2]);
      if (s_lo < d2_lo + dst.bytes && d2_lo < s_lo + src.bytes) {
        std::fprintf(stderr, "[minicomm][allreduce] FATAL src overlaps dst\n");
        std::fflush(stderr);
        std::abort();
      }
      if (r1 < r2 && d1_lo < d2_lo + dst.bytes && d2_lo < d1_lo + dst.bytes) {
        std::fprintf(stderr, "[minicomm][allreduce] FATAL dst overlaps peer dst\n");
        std::fflush(stderr);
        std::abort();
      }
    }
  }
}

template <typename T>
inline void launch_allreduce_2step_impl(const CommGroup& g, const PeerCtrl& ctrl,
                                        const PeerMem& src, const PeerMem& dst, std::size_t count,
                                        cudaStream_t stream, int max_ctas,
                                        std::uint64_t timeout_ns) {
  const int eff_ctas = resolve_max_ctas(max_ctas);
  if (!valid_group(g) || count > (static_cast<std::size_t>(-1) / sizeof(T))) {
    std::fprintf(stderr, "[minicomm][allreduce] FATAL invalid group or count overflow\n");
    std::fflush(stderr);
    std::abort();
  }
  const std::size_t bytes = count * sizeof(T);
  validate_src_dst_ipc(g, ctrl, src, dst, bytes);

  // Step 1 (epoch e1): ReduceScatter own 16B-aligned vector-group slice into dst.ptrs[me].
  std::size_t my_start = 0, my_len = 0;
  allreduce_slice_bounds<T>(count, g.rank, g.world_size, &my_start, &my_len);
  if (g.world_size > 1) allreduce_ready_kernel<<<1, 32, 0, stream>>>(g, ctrl, timeout_ns);
  if (my_len > 0) {
    constexpr std::size_t kV = 16u / sizeof(T);
    const std::size_t threads = (my_len * sizeof(T) >= 524288u) ? 512u : 256u;
    const std::size_t need = ((my_len + kV - 1u) / kV + (threads - 1u)) / threads;
    const int grid = (need < static_cast<std::size_t>(eff_ctas)) ? static_cast<int>(need) : eff_ctas;
    auto* my_dst = static_cast<std::uint8_t*>(dst.ptrs[g.rank]) + my_start * sizeof(T);
    allreduce_reduce_range_kernel<T><<<grid, static_cast<unsigned>(threads), 0, stream>>>(
        g, src, my_start, my_dst, my_len);
  }
  allreduce_ack_kernel<<<1, 32, 0, stream>>>(g, ctrl, timeout_ns);

  // Step 2 (epoch e2): AllGather remaining W-1 reduced slices directly from dst.ptrs[r] (skip self).
  if (g.world_size > 1) {
    allreduce_ready_kernel<<<1, 32, 0, stream>>>(g, ctrl, timeout_ns);
    if (count > 0) {
      allreduce_2step_ag_kernel<T><<<eff_ctas, 256, 0, stream>>>(g, dst, count);
    }
  }
  allreduce_ack_kernel<<<1, 32, 0, stream>>>(g, ctrl, timeout_ns);
}

inline void launch_allreduce_1shot_fp32(const CommGroup& g, const PeerCtrl& c, const PeerMem& s,
                                        void* d, std::size_t n, cudaStream_t st, int mc = 0,
                                        std::uint64_t to = 5000000000ULL) {
  launch_allreduce_1shot_impl<float>(g, c, s, d, n, st, mc, to);
}
inline void launch_allreduce_1shot_bf16(const CommGroup& g, const PeerCtrl& c, const PeerMem& s,
                                        void* d, std::size_t n, cudaStream_t st, int mc = 0,
                                        std::uint64_t to = 5000000000ULL) {
  launch_allreduce_1shot_impl<__nv_bfloat16>(g, c, s, d, n, st, mc, to);
}
inline void launch_reduce_scatter_fp32(const CommGroup& g, const PeerCtrl& c, const PeerMem& s,
                                       void* d, std::size_t rc, cudaStream_t st, int mc = 0,
                                       std::uint64_t to = 5000000000ULL) {
  launch_reduce_scatter_impl<float>(g, c, s, d, rc, st, mc, to);
}
inline void launch_reduce_scatter_bf16(const CommGroup& g, const PeerCtrl& c, const PeerMem& s,
                                       void* d, std::size_t rc, cudaStream_t st, int mc = 0,
                                       std::uint64_t to = 5000000000ULL) {
  launch_reduce_scatter_impl<__nv_bfloat16>(g, c, s, d, rc, st, mc, to);
}
inline void launch_allreduce_2step_fp32(const CommGroup& g, const PeerCtrl& c, const PeerMem& s,
                                        const PeerMem& d, std::size_t n, cudaStream_t st,
                                        int mc = 0, std::uint64_t to = 5000000000ULL) {
  launch_allreduce_2step_impl<float>(g, c, s, d, n, st, mc, to);
}
inline void launch_allreduce_2step_bf16(const CommGroup& g, const PeerCtrl& c, const PeerMem& s,
                                        const PeerMem& d, std::size_t n, cudaStream_t st,
                                        int mc = 0, std::uint64_t to = 5000000000ULL) {
  launch_allreduce_2step_impl<__nv_bfloat16>(g, c, s, d, n, st, mc, to);
}

template <typename T>
inline void launch_allreduce_auto_impl(const CommGroup& g, const PeerCtrl& c, const PeerMem& s,
                                       const PeerMem& d, std::size_t n, cudaStream_t st, int mc,
                                       std::uint64_t to) {
  if (!valid_group(g) || n > (static_cast<std::size_t>(-1) / sizeof(T))) {
    std::fprintf(stderr, "[minicomm][allreduce] FATAL invalid group or count overflow\n");
    std::fflush(stderr);
    std::abort();
  }
  if (g.world_size <= 2 || n <= (kAllReduce2StepMinBytes / sizeof(T))) {
    validate_src_dst_ipc(g, c, s, d, n * sizeof(T));
    launch_allreduce_1shot_impl<T>(g, c, s, d.ptrs[g.rank], n, st, mc, to);
  } else {
    launch_allreduce_2step_impl<T>(g, c, s, d, n, st, mc, to);
  }
}

inline void launch_allreduce_fp32(const CommGroup& g, const PeerCtrl& c, const PeerMem& s,
                                  const PeerMem& d, std::size_t n, cudaStream_t st, int mc = 0,
                                  std::uint64_t to = 5000000000ULL) {
  launch_allreduce_auto_impl<float>(g, c, s, d, n, st, mc, to);
}
inline void launch_allreduce_bf16(const CommGroup& g, const PeerCtrl& c, const PeerMem& s,
                                  const PeerMem& d, std::size_t n, cudaStream_t st, int mc = 0,
                                  std::uint64_t to = 5000000000ULL) {
  launch_allreduce_auto_impl<__nv_bfloat16>(g, c, s, d, n, st, mc, to);
}

#endif  // defined(__CUDACC__)

}  // namespace minicomm
