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

inline constexpr std::size_t kAllReduce1ShotFusedMaxBytes = 65536;  // 64 KiB single-CTA fused cap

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
  if (threadIdx.x == 0) {
    local_ctrl->gpu_seq.value = e;
  }
}

__global__ inline void allreduce_ready_kernel(CommGroup g, PeerCtrl ctrl,
                                              std::uint64_t timeout_ns) {
  if (blockIdx.x != 0) return;
  allreduce_ready_cta(g, ctrl, timeout_ns);
}

__global__ inline void allreduce_ack_kernel(CommGroup g, PeerCtrl ctrl, std::uint64_t timeout_ns) {
  if (blockIdx.x != 0) return;
  allreduce_ack_cta(g, ctrl, timeout_ns);
}

// Deterministic rank-order (0..W-1) FP32 accumulation body for 1-shot Direct Pull AllReduce.
template <typename T>
__device__ __forceinline__ void allreduce_1shot_body(const CommGroup& g, const PeerMem& src,
                                                     void* __restrict__ dst, std::size_t count,
                                                     std::size_t tid, std::size_t nthreads) {
  if (count == 0) return;
  constexpr std::size_t kVecElems = 16u / sizeof(T);
  const std::size_t full_groups = count / kVecElems;
  const std::size_t tail = count % kVecElems;
  const int ws = g.world_size;

  auto* __restrict__ dst4 = static_cast<uint4*>(dst);
  for (std::size_t idx = tid; idx < full_groups; idx += nthreads) {
    if constexpr (sizeof(T) == 4) {
      float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
      for (int r = 0; r < ws; ++r) {
        const uint4 raw = static_cast<const uint4*>(src.ptrs[r])[idx];
        float f[4];
        std::memcpy(f, &raw, sizeof(f));
        acc[0] += f[0];
        acc[1] += f[1];
        acc[2] += f[2];
        acc[3] += f[3];
      }
      uint4 out{};
      std::memcpy(&out, acc, sizeof(out));
      dst4[idx] = out;
    } else {
      float acc[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
      for (int r = 0; r < ws; ++r) {
        const uint4 raw = static_cast<const uint4*>(src.ptrs[r])[idx];
        __nv_bfloat162 b2[4];
        std::memcpy(b2, &raw, sizeof(b2));
#pragma unroll
        for (int j = 0; j < 4; ++j) {
          const float2 f2 = __bfloat1622float2(b2[j]);
          acc[j * 2] += f2.x;
          acc[j * 2 + 1] += f2.y;
        }
      }
      __nv_bfloat162 ob2[4];
#pragma unroll
      for (int j = 0; j < 4; ++j) {
        ob2[j] = __float22bfloat162_rn(make_float2(acc[j * 2], acc[j * 2 + 1]));
      }
      uint4 out{};
      std::memcpy(&out, ob2, sizeof(out));
      dst4[idx] = out;
    }
  }

  if (tail > 0 && tid == 0) {
    const std::size_t base = full_groups * kVecElems;
    auto* __restrict__ dst_t = static_cast<T*>(dst);
    for (std::size_t k = 0; k < tail; ++k) {
      float acc = 0.0f;
      for (int r = 0; r < ws; ++r) {
        const auto* src_t = static_cast<const T*>(src.ptrs[r]);
        if constexpr (sizeof(T) == 4) {
          acc += src_t[base + k];
        } else {
          acc += __bfloat162float(src_t[base + k]);
        }
      }
      if constexpr (sizeof(T) == 4) {
        dst_t[base + k] = acc;
      } else {
        dst_t[base + k] = __float2bfloat16_rn(acc);
      }
    }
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
  allreduce_1shot_body<T>(g, src, dst, count, threadIdx.x, blockDim.x);
  __syncthreads();
  allreduce_ack_cta(g, ctrl, timeout_ns);
}

template <typename T>
__global__ inline void allreduce_1shot_pull_kernel(CommGroup g, PeerMem src, void* __restrict__ dst,
                                                   std::size_t count) {
  const std::size_t tid = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  const std::size_t nthreads = static_cast<std::size_t>(gridDim.x) * blockDim.x;
  allreduce_1shot_body<T>(g, src, dst, count, tid, nthreads);
}

template <typename T>
inline void launch_allreduce_1shot_impl(const CommGroup& g, const PeerCtrl& ctrl,
                                        const PeerMem& src, void* dst, std::size_t count,
                                        cudaStream_t stream, int max_ctas,
                                        std::uint64_t timeout_ns) {
  if (!valid_group(g) || max_ctas < 0 || max_ctas > 65535 ||
      count > (static_cast<std::size_t>(-1) / sizeof(T))) {
    std::fprintf(stderr, "[minicomm][allreduce] FATAL invalid group/max_ctas/count\n");
    std::fflush(stderr);
    std::abort();
  }
  const std::size_t bytes = count * sizeof(T);
  validate_peer_mem_disjoint_ctrl(g, src, ctrl, bytes, 15u);
  for (int r = 0; r < g.world_size; ++r) {
    const std::uintptr_t s_lo = reinterpret_cast<std::uintptr_t>(src.ptrs[r]);
    const std::uintptr_t c_lo = reinterpret_cast<std::uintptr_t>(ctrl.ptrs[r]);
    if (s_lo + src.bytes < s_lo || c_lo + ctrl.bytes < c_lo) {
      std::fprintf(stderr, "[minicomm][allreduce] FATAL IPC address wraparound\n");
      std::fflush(stderr);
      std::abort();
    }
    for (int r2 = 0; r2 < g.world_size; ++r2) {
      const std::uintptr_t c2_lo = reinterpret_cast<std::uintptr_t>(ctrl.ptrs[r2]);
      if (s_lo < c2_lo + ctrl.bytes && c2_lo < s_lo + src.bytes) {
        std::fprintf(stderr, "[minicomm][allreduce] FATAL src overlaps peer ctrl\n");
        std::fflush(stderr);
        std::abort();
      }
    }
  }
  if (bytes > 0) {
    const std::uintptr_t d_lo = reinterpret_cast<std::uintptr_t>(dst);
    const std::uintptr_t d_hi = d_lo + bytes;
    if (dst == nullptr || (d_lo & 15u) != 0u || d_hi < d_lo) {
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

  const int eff_max_ctas = (max_ctas == 0) ? 96 : max_ctas;
  if (bytes <= kAllReduce1ShotFusedMaxBytes || eff_max_ctas == 1) {
    allreduce_1shot_fused_kernel<T><<<1, 256, 0, stream>>>(g, ctrl, src, dst, count, timeout_ns);
    return;
  }

  constexpr std::size_t kVecElems = 16u / sizeof(T);
  const std::size_t groups = (count + kVecElems - 1u) / kVecElems;
  const std::size_t need_ctas = (groups + 255u) / 256u;
  const int grid = (need_ctas < static_cast<std::size_t>(eff_max_ctas))
                       ? static_cast<int>(need_ctas)
                       : eff_max_ctas;
  if (g.world_size > 1) {
    allreduce_ready_kernel<<<1, 32, 0, stream>>>(g, ctrl, timeout_ns);
  }
  allreduce_1shot_pull_kernel<T><<<grid, 256, 0, stream>>>(g, src, dst, count);
  allreduce_ack_kernel<<<1, 32, 0, stream>>>(g, ctrl, timeout_ns);
}

inline void launch_allreduce_1shot_fp32(const CommGroup& g, const PeerCtrl& ctrl,
                                        const PeerMem& src, void* dst, std::size_t count,
                                        cudaStream_t stream, int max_ctas = 0,
                                        std::uint64_t timeout_ns = 5000000000ULL) {
  launch_allreduce_1shot_impl<float>(g, ctrl, src, dst, count, stream, max_ctas, timeout_ns);
}

inline void launch_allreduce_1shot_bf16(const CommGroup& g, const PeerCtrl& ctrl,
                                        const PeerMem& src, void* dst, std::size_t count,
                                        cudaStream_t stream, int max_ctas = 0,
                                        std::uint64_t timeout_ns = 5000000000ULL) {
  launch_allreduce_1shot_impl<__nv_bfloat16>(g, ctrl, src, dst, count, stream, max_ctas,
                                             timeout_ns);
}

#endif  // defined(__CUDACC__)

}  // namespace minicomm
