#pragma once

#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <type_traits>

#if defined(__CUDACC__)
#include <cuda_bf16.h>
#endif

#include "minicomm/moe.cuh"

namespace minicomm {

// Non-owning POD channel for zero-copy Direct Pull MoE Combine.
// Each rank `dst` writes its locally weighted-reduced BF16 rows into `partial_out.ptrs[dst]`
// at fixed slot `(src * M + i) * H` (2*W*M*H bytes, 16B aligned).
struct MoECombineChannel {
  MoEConfig cfg;
  PeerBufferView ctrl;
  PeerBufferView partial_out;
};

static_assert(std::is_trivially_copyable_v<MoECombineChannel>,
              "MoECombineChannel must be trivially copyable POD");

inline MoECombineChannel make_moe_combine_channel(const MoEConfig& cfg,
                                                  const PeerBufferView& ctrl_v,
                                                  const PeerBufferView& partial_out_v) noexcept {
  validate_moe_config(cfg);
  const std::size_t need_partial = moe_recv_tokens_bytes(cfg);
  bool ok = (ctrl_v.world_size == cfg.world_size && ctrl_v.rank == cfg.rank &&
             partial_out_v.world_size == cfg.world_size && partial_out_v.rank == cfg.rank &&
             ctrl_v.bytes >= sizeof(ChannelCtrl) && partial_out_v.bytes >= need_partial);
  for (int r = 0; ok && r < cfg.world_size; ++r) {
    if (ctrl_v.ptrs[r] == nullptr || partial_out_v.ptrs[r] == nullptr ||
        (reinterpret_cast<std::uintptr_t>(ctrl_v.ptrs[r]) & (alignof(ChannelCtrl) - 1)) != 0u ||
        (reinterpret_cast<std::uintptr_t>(partial_out_v.ptrs[r]) & 15u) != 0u) {
      ok = false;
      break;
    }
    const std::uintptr_t c_lo = reinterpret_cast<std::uintptr_t>(ctrl_v.ptrs[r]);
    const std::uintptr_t c_hi = c_lo + ctrl_v.bytes;
    const std::uintptr_t p_lo = reinterpret_cast<std::uintptr_t>(partial_out_v.ptrs[r]);
    const std::uintptr_t p_hi = p_lo + partial_out_v.bytes;
    if (c_lo < p_hi && p_lo < c_hi) {
      ok = false;
      break;
    }
  }
  if (!ok) {
    std::fprintf(stderr, "[minicomm][moe] FATAL make_moe_combine_channel: invalid views\n");
    std::fflush(stderr);
    std::abort();
  }
  return MoECombineChannel{cfg, ctrl_v, partial_out_v};
}

#if defined(__CUDACC__)

__global__ inline void moe_combine_ready_kernel(MoECombineChannel ch, std::uint64_t timeout_ns) {
  if (blockIdx.x != 0) return;
  const int me = ch.cfg.rank;
  const int ws = ch.cfg.world_size;
  const int r = static_cast<int>(threadIdx.x);
  if (ws > 1 && r < ws && r != me) {
    auto* local_ctrl = static_cast<ChannelCtrl*>(ch.ctrl.ptrs[me]);
    auto* peer_ctrl = static_cast<ChannelCtrl*>(ch.ctrl.ptrs[r]);
    const std::uint64_t e = local_ctrl->gpu_seq.value + 1ULL;
    const int s = static_cast<int>((e - 1ULL) & 1ULL);
    signal_sys(&peer_ctrl->ready[s][me].value, e);
    wait_sys(&local_ctrl->ready[s][r].value, e, timeout_ns);
  }
}

// Shared CTA-level Combine body for a range of tokens `[start_t, num_tokens)` strided by `step_t`.
__device__ __forceinline__ void moe_combine_tokens_cta(const MoECombineChannel& ch,
                                                       const MoERoutePlan& plan,
                                                       const int* __restrict__ d_num_tokens,
                                                       void* __restrict__ local_out, int start_t,
                                                       int step_t) {
  const int me = ch.cfg.rank;
  const int ws = ch.cfg.world_size;
  const int max_m = ch.cfg.max_tokens_per_rank;
  const int h_vecs = ch.cfg.hidden_dim / 8;

  __shared__ int s_num_tokens;
  __shared__ int s_slots[kMaxRanks];
  if (threadIdx.x == 0) {
    const int t = *d_num_tokens;
    if (t < 0 || t > max_m) __trap();
    s_num_tokens = t;
  }
  __syncthreads();

  const int num_tokens = s_num_tokens;
  auto* __restrict__ out4 = static_cast<uint4*>(local_out);
  const std::size_t me_slot_base = static_cast<std::size_t>(me) * static_cast<std::size_t>(max_m);

  for (int t = start_t; t < num_tokens; t += step_t) {
    if (static_cast<int>(threadIdx.x) < ws) {
      const int sl = plan.token_dst_slot[static_cast<std::size_t>(t) * static_cast<std::size_t>(ws) +
                                         threadIdx.x];
      if (sl < -1 || sl >= max_m) __trap();
      s_slots[threadIdx.x] = sl;
    }
    __syncthreads();

    for (int v = static_cast<int>(threadIdx.x); v < h_vecs; v += static_cast<int>(blockDim.x)) {
      float acc[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
      for (int dst = 0; dst < ws; ++dst) {
        const int sl = s_slots[dst];
        if (sl < 0) continue;
        const auto* __restrict__ p4 = static_cast<const uint4*>(ch.partial_out.ptrs[dst]);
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

__global__ inline void moe_combine_pull_kernel(MoECombineChannel ch, MoERoutePlan plan,
                                               const int* __restrict__ d_num_tokens,
                                               void* __restrict__ local_out) {
  moe_combine_tokens_cta(ch, plan, d_num_tokens, local_out, static_cast<int>(blockIdx.x),
                         static_cast<int>(gridDim.x));
}

// Single-CTA fused low-latency Decode Combine (1 kernel launch total for M <= 8).
__global__ inline void moe_combine_fused_kernel(MoECombineChannel ch, MoERoutePlan plan,
                                                const int* __restrict__ d_num_tokens,
                                                void* __restrict__ local_out,
                                                std::uint64_t timeout_ns) {
  if (gridDim.x != 1 || gridDim.y != 1 || gridDim.z != 1 || blockDim.y != 1 || blockDim.z != 1 ||
      static_cast<int>(blockDim.x) < ch.cfg.world_size) {
    __trap();
  }
  const int me = ch.cfg.rank;
  const int ws = ch.cfg.world_size;
  auto* local_ctrl = static_cast<ChannelCtrl*>(ch.ctrl.ptrs[me]);
  const std::uint64_t e = local_ctrl->gpu_seq.value + 1ULL;
  const int s = static_cast<int>((e - 1ULL) & 1ULL);
  const int r = static_cast<int>(threadIdx.x);
  if (ws > 1 && r < ws && r != me) {
    auto* peer_ctrl = static_cast<ChannelCtrl*>(ch.ctrl.ptrs[r]);
    signal_sys(&peer_ctrl->ready[s][me].value, e);
    wait_sys(&local_ctrl->ready[s][r].value, e, timeout_ns);
  }
  __syncthreads();

  moe_combine_tokens_cta(ch, plan, d_num_tokens, local_out, 0, 1);

  if (ws > 1 && r < ws && r != me) {
    auto* peer_ctrl = static_cast<ChannelCtrl*>(ch.ctrl.ptrs[r]);
    signal_sys(&peer_ctrl->ack[s][me].value, e);
    wait_sys(&local_ctrl->ack[s][r].value, e, timeout_ns);
  }
  __syncthreads();
  if (threadIdx.x == 0) {
    local_ctrl->gpu_seq.value = e;
  }
}

__global__ inline void moe_combine_ack_kernel(MoECombineChannel ch, std::uint64_t timeout_ns) {
  if (blockIdx.x != 0) return;
  const int me = ch.cfg.rank;
  const int ws = ch.cfg.world_size;
  auto* local_ctrl = static_cast<ChannelCtrl*>(ch.ctrl.ptrs[me]);
  const std::uint64_t e = local_ctrl->gpu_seq.value + 1ULL;
  const int s = static_cast<int>((e - 1ULL) & 1ULL);
  const int r = static_cast<int>(threadIdx.x);
  if (ws > 1 && r < ws && r != me) {
    auto* peer_ctrl = static_cast<ChannelCtrl*>(ch.ctrl.ptrs[r]);
    signal_sys(&peer_ctrl->ack[s][me].value, e);
    wait_sys(&local_ctrl->ack[s][r].value, e, timeout_ns);
  }
  __syncthreads();
  if (threadIdx.x == 0) {
    local_ctrl->gpu_seq.value = e;
  }
}

inline void launch_moe_combine(const MoECombineChannel& ch, const MoERoutePlan& plan,
                               const int* d_num_tokens, void* local_out, cudaStream_t stream,
                               std::uint64_t timeout_ns = 5000000000ULL) {
  if (d_num_tokens == nullptr || local_out == nullptr || plan.token_dst_slot == nullptr ||
      (reinterpret_cast<std::uintptr_t>(d_num_tokens) & 3u) != 0u ||
      (reinterpret_cast<std::uintptr_t>(plan.token_dst_slot) & 3u) != 0u ||
      (reinterpret_cast<std::uintptr_t>(local_out) & 15u) != 0u) {
    std::fprintf(stderr, "[minicomm][moe] FATAL launch_moe_combine: invalid args\n");
    std::fflush(stderr);
    std::abort();
  }
  const int me = ch.cfg.rank;
  const std::size_t out_bytes = moe_src_tokens_bytes(ch.cfg);
  const std::size_t slot_bytes = static_cast<std::size_t>(ch.cfg.max_tokens_per_rank) *
                                 static_cast<std::size_t>(ch.cfg.world_size) * sizeof(int);
  const std::uintptr_t o_lo = reinterpret_cast<std::uintptr_t>(local_out);
  const std::uintptr_t o_hi = o_lo + out_bytes;
  const std::uintptr_t forbidden_lo[4] = {
      reinterpret_cast<std::uintptr_t>(ch.ctrl.ptrs[me]),
      reinterpret_cast<std::uintptr_t>(ch.partial_out.ptrs[me]),
      reinterpret_cast<std::uintptr_t>(plan.token_dst_slot),
      reinterpret_cast<std::uintptr_t>(d_num_tokens),
  };
  const std::size_t forbidden_sz[4] = {
      ch.ctrl.bytes,
      ch.partial_out.bytes,
      slot_bytes,
      sizeof(int),
  };
  for (int i = 0; i < 4; ++i) {
    if (o_lo < forbidden_lo[i] + forbidden_sz[i] && forbidden_lo[i] < o_hi) {
      std::fprintf(stderr, "[minicomm][moe] FATAL launch_moe_combine: local_out overlap\n");
      std::fflush(stderr);
      std::abort();
    }
  }

  if (ch.cfg.max_tokens_per_rank <= kMoEDecodeFusedMaxTokens) {
    moe_combine_fused_kernel<<<1, 256, 0, stream>>>(ch, plan, d_num_tokens, local_out, timeout_ns);
    return;
  }
  const int grid_ctas = (ch.cfg.max_tokens_per_rank < 96) ? ch.cfg.max_tokens_per_rank : 96;
  if (ch.cfg.world_size > 1) {
    moe_combine_ready_kernel<<<1, 32, 0, stream>>>(ch, timeout_ns);
  }
  moe_combine_pull_kernel<<<grid_ctas, 256, 0, stream>>>(ch, plan, d_num_tokens, local_out);
  moe_combine_ack_kernel<<<1, 32, 0, stream>>>(ch, timeout_ns);
}

#endif  // defined(__CUDACC__)

}  // namespace minicomm
