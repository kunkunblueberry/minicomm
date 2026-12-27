#pragma once

#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>

#if defined(__CUDACC__)
#include <cuda_bf16.h>
#endif

#include "minicomm/moe.cuh"

namespace minicomm {

#if defined(__CUDACC__)

__global__ inline void moe_combine_ready_kernel(CommGroup g, PeerCtrl ctrl,
                                                std::uint64_t timeout_ns) {
  if (blockIdx.x != 0) return;
  const int r = static_cast<int>(threadIdx.x);
  if (g.world_size > 1 && r < g.world_size && r != g.rank) {
    ChannelCtrl* local_ctrl = ctrl.ptrs[g.rank];
    const std::uint64_t e = local_ctrl->gpu_seq.value + 1ULL;
    const int slot = (ctrl.depth == 2) ? static_cast<int>((e - 1ULL) & 1ULL) : 0;
    signal_sys(&ctrl.ptrs[r]->ready[slot][g.rank].value, e);
    wait_sys(&local_ctrl->ready[slot][r].value, e, timeout_ns);
  }
}

// Shared CTA-level Combine body for tokens `[start_t, num_tokens)` strided by `step_t`.
__device__ __forceinline__ void moe_combine_tokens_cta(const CommGroup& g, const MoEShape& s,
                                                       const PeerMem& partial_out,
                                                       const MoERoutePlan& plan,
                                                       const int* __restrict__ d_num_tokens,
                                                       void* __restrict__ local_out, int start_t,
                                                       int step_t) {
  const int me = g.rank;
  const int ws = g.world_size;
  const int h_vecs = s.hidden_dim / 8;

  __shared__ int s_num_tokens;
  __shared__ int s_slots[kMaxRanks];
  if (threadIdx.x == 0) {
    const int t = *d_num_tokens;
    if (t < 0 || t > s.max_tokens) __trap();
    s_num_tokens = t;
  }
  __syncthreads();

  const int num_tokens = s_num_tokens;
  auto* __restrict__ out4 = static_cast<uint4*>(local_out);
  const std::size_t me_slot_base =
      static_cast<std::size_t>(me) * static_cast<std::size_t>(s.max_tokens);

  for (int t = start_t; t < num_tokens; t += step_t) {
    if (static_cast<int>(threadIdx.x) < ws) {
      const int sl = plan.token_dst_slot[static_cast<std::size_t>(t) * static_cast<std::size_t>(ws) +
                                         threadIdx.x];
      if (sl < -1 || sl >= s.max_tokens) __trap();
      s_slots[threadIdx.x] = sl;
    }
    __syncthreads();

    for (int v = static_cast<int>(threadIdx.x); v < h_vecs; v += static_cast<int>(blockDim.x)) {
      float acc[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
      for (int dst = 0; dst < ws; ++dst) {
        const int sl = s_slots[dst];
        if (sl < 0) continue;
        const auto* __restrict__ p4 = static_cast<const uint4*>(partial_out.ptrs[dst]);
        const std::size_t row = me_slot_base + static_cast<std::size_t>(sl);
        const uint4 raw = p4[row * static_cast<std::size_t>(h_vecs) + static_cast<std::size_t>(v)];
        const auto* b2 = reinterpret_cast<const __nv_bfloat162*>(&raw);
#pragma unroll
        for (int j = 0; j < 4; ++j) {
          const float2 f2 = __bfloat1622float2(b2[j]);
          acc[j * 2] += f2.x;
          acc[j * 2 + 1] += f2.y;
        }
      }
      uint4 packed{};
      auto* ob2 = reinterpret_cast<__nv_bfloat162*>(&packed);
#pragma unroll
      for (int j = 0; j < 4; ++j) {
        ob2[j] = __float22bfloat162_rn(make_float2(acc[j * 2], acc[j * 2 + 1]));
      }
      out4[static_cast<std::size_t>(t) * static_cast<std::size_t>(h_vecs) +
           static_cast<std::size_t>(v)] = packed;
    }
    __syncthreads();
  }
}

__global__ inline void moe_combine_pull_kernel(CommGroup g, MoEShape s, PeerMem partial_out,
                                               MoERoutePlan plan,
                                               const int* __restrict__ d_num_tokens,
                                               void* __restrict__ local_out) {
  moe_combine_tokens_cta(g, s, partial_out, plan, d_num_tokens, local_out,
                         static_cast<int>(blockIdx.x), static_cast<int>(gridDim.x));
}

// Single-CTA fused low-latency Decode Combine (1 kernel launch total for M <= 1).
__global__ inline void moe_combine_fused_kernel(CommGroup g, PeerCtrl ctrl, MoEShape s,
                                                PeerMem partial_out, MoERoutePlan plan,
                                                const int* __restrict__ d_num_tokens,
                                                void* __restrict__ local_out,
                                                std::uint64_t timeout_ns) {
  if (gridDim.x != 1 || gridDim.y != 1 || gridDim.z != 1 || blockDim.y != 1 || blockDim.z != 1 ||
      static_cast<int>(blockDim.x) < g.world_size) {
    __trap();
  }
  ChannelCtrl* local_ctrl = ctrl.ptrs[g.rank];
  const std::uint64_t e = local_ctrl->gpu_seq.value + 1ULL;
  const int slot = (ctrl.depth == 2) ? static_cast<int>((e - 1ULL) & 1ULL) : 0;
  const int r = static_cast<int>(threadIdx.x);
  if (g.world_size > 1 && r < g.world_size && r != g.rank) {
    signal_sys(&ctrl.ptrs[r]->ready[slot][g.rank].value, e);
    wait_sys(&local_ctrl->ready[slot][r].value, e, timeout_ns);
  }
  __syncthreads();

  moe_combine_tokens_cta(g, s, partial_out, plan, d_num_tokens, local_out, 0, 1);

  if (g.world_size > 1 && r < g.world_size && r != g.rank) {
    signal_sys(&ctrl.ptrs[r]->ack[slot][g.rank].value, e);
    wait_sys(&local_ctrl->ack[slot][r].value, e, timeout_ns);
  }
  __syncthreads();
  if (threadIdx.x == 0) {
    local_ctrl->gpu_seq.value = e;
  }
}

__global__ inline void moe_combine_ack_kernel(CommGroup g, PeerCtrl ctrl,
                                              std::uint64_t timeout_ns) {
  if (blockIdx.x != 0) return;
  ChannelCtrl* local_ctrl = ctrl.ptrs[g.rank];
  const std::uint64_t e = local_ctrl->gpu_seq.value + 1ULL;
  const int slot = (ctrl.depth == 2) ? static_cast<int>((e - 1ULL) & 1ULL) : 0;
  const int r = static_cast<int>(threadIdx.x);
  if (g.world_size > 1 && r < g.world_size && r != g.rank) {
    signal_sys(&ctrl.ptrs[r]->ack[slot][g.rank].value, e);
    wait_sys(&local_ctrl->ack[slot][r].value, e, timeout_ns);
  }
  __syncthreads();
  if (threadIdx.x == 0) {
    local_ctrl->gpu_seq.value = e;
  }
}

inline void launch_moe_combine(const CommGroup& g, const PeerCtrl& ctrl, const MoEShape& s,
                               const PeerMem& partial_out, const MoERoutePlan& plan,
                               const int* d_num_tokens, void* local_out, cudaStream_t stream,
                               std::uint64_t timeout_ns = 5000000000ULL) {
  validate_moe_shape(g, s);
  validate_peer_mem_disjoint_ctrl(g, partial_out, ctrl, moe_recv_tokens_bytes(g, s), 15u);
  if (d_num_tokens == nullptr || local_out == nullptr || plan.token_dst_slot == nullptr ||
      (reinterpret_cast<std::uintptr_t>(d_num_tokens) & 3u) != 0u ||
      (reinterpret_cast<std::uintptr_t>(plan.token_dst_slot) & 3u) != 0u ||
      (reinterpret_cast<std::uintptr_t>(local_out) & 15u) != 0u) {
    std::fprintf(stderr, "[minicomm][moe] FATAL launch_moe_combine: invalid args\n");
    std::fflush(stderr);
    std::abort();
  }
  const std::size_t out_bytes = moe_src_tokens_bytes(g, s);
  const std::size_t slot_bytes = static_cast<std::size_t>(s.max_tokens) *
                                 static_cast<std::size_t>(g.world_size) * sizeof(int);
  const std::uintptr_t o_lo = reinterpret_cast<std::uintptr_t>(local_out);
  const std::uintptr_t o_hi = o_lo + out_bytes;
  const std::uintptr_t local_forbid_lo[2] = {
      reinterpret_cast<std::uintptr_t>(plan.token_dst_slot),
      reinterpret_cast<std::uintptr_t>(d_num_tokens),
  };
  const std::size_t local_forbid_sz[2] = {slot_bytes, sizeof(int)};
  for (int i = 0; i < 2; ++i) {
    if (o_lo < local_forbid_lo[i] + local_forbid_sz[i] && local_forbid_lo[i] < o_hi) {
      std::fprintf(stderr, "[minicomm][moe] FATAL launch_moe_combine: local_out overlap\n");
      std::fflush(stderr);
      std::abort();
    }
  }
  for (int r = 0; r < g.world_size; ++r) {
    const std::uintptr_t ipc_lo[2] = {
        reinterpret_cast<std::uintptr_t>(ctrl.ptrs[r]),
        reinterpret_cast<std::uintptr_t>(partial_out.ptrs[r]),
    };
    const std::size_t ipc_sz[2] = {ctrl.bytes, partial_out.bytes};
    for (int i = 0; i < 2; ++i) {
      if (o_lo < ipc_lo[i] + ipc_sz[i] && ipc_lo[i] < o_hi) {
        std::fprintf(stderr, "[minicomm][moe] FATAL launch_moe_combine: local_out overlaps IPC\n");
        std::fflush(stderr);
        std::abort();
      }
    }
  }

  if (s.max_tokens <= kMoEDecodeFusedMaxTokens) {
    moe_combine_fused_kernel<<<1, 256, 0, stream>>>(g, ctrl, s, partial_out, plan, d_num_tokens,
                                                    local_out, timeout_ns);
    return;
  }
  const int grid_ctas = (s.max_tokens < 96) ? s.max_tokens : 96;
  if (g.world_size > 1) {
    moe_combine_ready_kernel<<<1, 32, 0, stream>>>(g, ctrl, timeout_ns);
  }
  moe_combine_pull_kernel<<<grid_ctas, 256, 0, stream>>>(g, s, partial_out, plan, d_num_tokens,
                                                         local_out);
  moe_combine_ack_kernel<<<1, 32, 0, stream>>>(g, ctrl, timeout_ns);
}

#endif  // defined(__CUDACC__)

}  // namespace minicomm
