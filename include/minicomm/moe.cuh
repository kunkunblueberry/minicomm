#pragma once

#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <type_traits>

#include "minicomm/channel.cuh"
#include "minicomm/resources.hpp"

namespace minicomm {

inline constexpr int kMaxMoETopK = 16;

// Fixed-capacity MoE geometry POD validated once at setup time (E%W==0, H%8==0, 1<=K<=16).
struct MoEConfig {
  int world_size;
  int rank;
  int num_experts;
  int top_k;
  int hidden_dim;
  int max_tokens_per_rank;
};

static_assert(std::is_trivially_copyable_v<MoEConfig>, "MoEConfig must be trivially copyable POD");

inline void validate_moe_config(const MoEConfig& cfg) noexcept {
  const bool ok = (cfg.world_size >= 1 && cfg.world_size <= kMaxRanks && cfg.rank >= 0 &&
                   cfg.rank < cfg.world_size && cfg.num_experts > 0 &&
                   (cfg.num_experts % cfg.world_size) == 0 && cfg.top_k >= 1 &&
                   cfg.top_k <= kMaxMoETopK && cfg.top_k <= cfg.num_experts &&
                   cfg.hidden_dim > 0 && (cfg.hidden_dim % 8) == 0 &&
                   cfg.max_tokens_per_rank > 0);
  if (!ok) {
    std::fprintf(stderr,
                 "[minicomm][moe] FATAL invalid MoEConfig (W=%d r=%d E=%d K=%d H=%d M=%d)\n",
                 cfg.world_size, cfg.rank, cfg.num_experts, cfg.top_k, cfg.hidden_dim,
                 cfg.max_tokens_per_rank);
    std::fflush(stderr);
    std::abort();
  }
}

// Non-owning POD view over caller-owned local routing metadata (kept alive through Combine).
struct MoERoutePlan {
  int* send_counts;     // [W]
  int* send_token_idx;  // [W * M]
  int* token_dst_slot;  // [M * W]
};

static_assert(std::is_trivially_copyable_v<MoERoutePlan>,
              "MoERoutePlan must be trivially copyable POD");

inline std::size_t moe_route_plan_bytes(const MoEConfig& cfg) noexcept {
  validate_moe_config(cfg);
  const std::size_t w = static_cast<std::size_t>(cfg.world_size);
  const std::size_t m = static_cast<std::size_t>(cfg.max_tokens_per_rank);
  return (w + 2u * w * m) * sizeof(int);
}

// Carves a caller-owned device buffer of at least `moe_route_plan_bytes(cfg)` into MoERoutePlan.
inline MoERoutePlan make_moe_route_plan(const MoEConfig& cfg, void* dev_buf,
                                        std::size_t buf_bytes) noexcept {
  validate_moe_config(cfg);
  const std::size_t need = moe_route_plan_bytes(cfg);
  if (dev_buf == nullptr || buf_bytes < need ||
      (reinterpret_cast<std::uintptr_t>(dev_buf) & 3u) != 0u) {
    std::fprintf(stderr, "[minicomm][moe] FATAL make_moe_route_plan: invalid buffer\n");
    std::fflush(stderr);
    std::abort();
  }
  const std::size_t w = static_cast<std::size_t>(cfg.world_size);
  const std::size_t m = static_cast<std::size_t>(cfg.max_tokens_per_rank);
  auto* base = static_cast<int*>(dev_buf);
  return MoERoutePlan{base, base + w, base + w + w * m};
}

#if defined(__CUDACC__)

// Single-CTA local dedup kernel (Graph-capturable via fixed `d_num_tokens`); traps on OOB or dup.
__global__ inline void moe_build_route_plan_kernel(MoEConfig cfg, const int* __restrict__ topk_idx,
                                                   const int* __restrict__ d_num_tokens,
                                                   MoERoutePlan plan) {
  if (gridDim.x != 1 || gridDim.y != 1 || gridDim.z != 1 || blockDim.y != 1 || blockDim.z != 1 ||
      static_cast<int>(blockDim.x) < cfg.world_size) {
    __trap();
  }

  __shared__ int s_num_tokens;
  if (threadIdx.x == 0) {
    const int t = *d_num_tokens;
    if (t < 0 || t > cfg.max_tokens_per_rank) __trap();
    s_num_tokens = t;
  }
  if (static_cast<int>(threadIdx.x) < cfg.world_size) {
    plan.send_counts[threadIdx.x] = 0;
  }
  __syncthreads();

  const int num_tokens = s_num_tokens;
  const int ws = cfg.world_size;
  const int k_top = cfg.top_k;
  const int e_total = cfg.num_experts;
  const int e_per_rank = e_total / ws;
  const int max_m = cfg.max_tokens_per_rank;

  const std::size_t n_tok = static_cast<std::size_t>(num_tokens);
  for (std::size_t t = threadIdx.x; t < n_tok; t += blockDim.x) {
    int seen[kMaxMoETopK];
    std::uint32_t rank_mask = 0u;
    const int* row = topk_idx + t * static_cast<std::size_t>(k_top);
    for (int k = 0; k < k_top; ++k) {
      const int eid = row[k];
      if (eid < 0 || eid >= e_total) __trap();
      for (int j = 0; j < k; ++j) {
        if (seen[j] == eid) __trap();
      }
      seen[k] = eid;
      const int dst = eid / e_per_rank;
      rank_mask |= (1u << static_cast<unsigned>(dst));
    }

    int* dst_slots = plan.token_dst_slot + t * static_cast<std::size_t>(ws);
    for (int dst = 0; dst < ws; ++dst) {
      if ((rank_mask & (1u << static_cast<unsigned>(dst))) != 0u) {
        const int slot = atomicAdd(&plan.send_counts[dst], 1);
        plan.send_token_idx[static_cast<std::size_t>(dst) * static_cast<std::size_t>(max_m) +
                            static_cast<std::size_t>(slot)] = static_cast<int>(t);
        dst_slots[dst] = slot;
      } else {
        dst_slots[dst] = -1;
      }
    }
  }
}

inline void launch_moe_route_plan(const MoEConfig& cfg, const int* topk_idx,
                                  const int* d_num_tokens, const MoERoutePlan& plan,
                                  cudaStream_t stream) {
  validate_moe_config(cfg);
  if (topk_idx == nullptr || d_num_tokens == nullptr || plan.send_counts == nullptr ||
      plan.send_token_idx == nullptr || plan.token_dst_slot == nullptr) {
    std::fprintf(stderr, "[minicomm][moe] FATAL launch_moe_route_plan: null pointer\n");
    std::fflush(stderr);
    std::abort();
  }
  moe_build_route_plan_kernel<<<1, 256, 0, stream>>>(cfg, topk_idx, d_num_tokens, plan);
}

// --- PR #17: Zero-Copy Direct Pull MoE Dispatch (fixed-slot, dedup per dst rank) ---

// Sender IPC metadata layout: send_counts[W] | send_token_idx[W*M] | topk_idx[M*K] | weights[M*K].
inline std::size_t moe_dispatch_meta_bytes(const MoEConfig& cfg) noexcept {
  validate_moe_config(cfg);
  const std::size_t w = static_cast<std::size_t>(cfg.world_size);
  const std::size_t m = static_cast<std::size_t>(cfg.max_tokens_per_rank);
  const std::size_t k = static_cast<std::size_t>(cfg.top_k);
  return (w + w * m + 2u * m * k) * sizeof(int);
}

inline std::size_t moe_token_row_bytes(const MoEConfig& cfg) noexcept {
  validate_moe_config(cfg);
  return static_cast<std::size_t>(cfg.hidden_dim) * 2u;  // BF16 = 2B/elem, H % 8 == 0 -> 16B aligned
}

inline std::size_t moe_src_tokens_bytes(const MoEConfig& cfg) noexcept {
  return static_cast<std::size_t>(cfg.max_tokens_per_rank) * moe_token_row_bytes(cfg);
}

inline std::size_t moe_recv_tokens_bytes(const MoEConfig& cfg) noexcept {
  return static_cast<std::size_t>(cfg.world_size) * moe_src_tokens_bytes(cfg);
}

// Non-owning POD channel binding IPC views owned by CommResources.
struct MoEDispatchChannel {
  MoEConfig cfg;
  PeerBufferView ctrl;
  PeerBufferView src_tokens;
  PeerBufferView meta;
};

static_assert(std::is_trivially_copyable_v<MoEDispatchChannel>,
              "MoEDispatchChannel must be trivially copyable POD");

// Non-owning POD view over caller-owned local Dispatch receive buffers.
struct MoEDispatchRecv {
  int* recv_counts;         // [W]
  void* recv_tokens;        // [W * M * H] BF16 (16B aligned)
  int* recv_topk_idx;       // [W * M * K]
  float* recv_topk_weights; // [W * M * K]
};

static_assert(std::is_trivially_copyable_v<MoEDispatchRecv>,
              "MoEDispatchRecv must be trivially copyable POD");

inline MoEDispatchChannel make_moe_dispatch_channel(const MoEConfig& cfg,
                                                    const PeerBufferView& ctrl_v,
                                                    const PeerBufferView& src_tokens_v,
                                                    const PeerBufferView& meta_v) noexcept {
  validate_moe_config(cfg);
  const std::size_t need_src = moe_src_tokens_bytes(cfg);
  const std::size_t need_meta = moe_dispatch_meta_bytes(cfg);
  bool ok = (ctrl_v.world_size == cfg.world_size && ctrl_v.rank == cfg.rank &&
             src_tokens_v.world_size == cfg.world_size && src_tokens_v.rank == cfg.rank &&
             meta_v.world_size == cfg.world_size && meta_v.rank == cfg.rank &&
             ctrl_v.bytes >= sizeof(ChannelCtrl) && src_tokens_v.bytes >= need_src &&
             meta_v.bytes >= need_meta);
  for (int r = 0; ok && r < cfg.world_size; ++r) {
    if (ctrl_v.ptrs[r] == nullptr || src_tokens_v.ptrs[r] == nullptr ||
        meta_v.ptrs[r] == nullptr ||
        (reinterpret_cast<std::uintptr_t>(ctrl_v.ptrs[r]) & (alignof(ChannelCtrl) - 1)) != 0u ||
        (reinterpret_cast<std::uintptr_t>(src_tokens_v.ptrs[r]) & 15u) != 0u ||
        (reinterpret_cast<std::uintptr_t>(meta_v.ptrs[r]) & 3u) != 0u) {
      ok = false;
      break;
    }
    const std::uintptr_t c_lo = reinterpret_cast<std::uintptr_t>(ctrl_v.ptrs[r]);
    const std::uintptr_t c_hi = c_lo + ctrl_v.bytes;
    const std::uintptr_t s_lo = reinterpret_cast<std::uintptr_t>(src_tokens_v.ptrs[r]);
    const std::uintptr_t s_hi = s_lo + src_tokens_v.bytes;
    const std::uintptr_t m_lo = reinterpret_cast<std::uintptr_t>(meta_v.ptrs[r]);
    const std::uintptr_t m_hi = m_lo + meta_v.bytes;
    if ((c_lo < s_hi && s_lo < c_hi) || (c_lo < m_hi && m_lo < c_hi) ||
        (s_lo < m_hi && m_lo < s_hi)) {
      ok = false;
      break;
    }
  }
  if (!ok) {
    std::fprintf(stderr, "[minicomm][moe] FATAL make_moe_dispatch_channel: invalid views\n");
    std::fflush(stderr);
    std::abort();
  }
  return MoEDispatchChannel{cfg, ctrl_v, src_tokens_v, meta_v};
}

inline constexpr int kMoEDecodeFusedMaxTokens = 1;

__device__ __forceinline__ void moe_stage_meta_cta(const MoEDispatchChannel& ch,
                                                   const MoERoutePlan& plan,
                                                   const int* __restrict__ topk_idx,
                                                   const float* __restrict__ topk_weights,
                                                   const int* __restrict__ d_num_tokens) {
  const int me = ch.cfg.rank;
  const int ws = ch.cfg.world_size;
  const int max_m = ch.cfg.max_tokens_per_rank;
  const int k_top = ch.cfg.top_k;

  __shared__ int s_num_tokens;
  if (threadIdx.x == 0) {
    const int t = *d_num_tokens;
    if (t < 0 || t > max_m) __trap();
    s_num_tokens = t;
  }
  __syncthreads();
  const int num_tokens = s_num_tokens;

  auto* m_counts = static_cast<int*>(ch.meta.ptrs[me]);
  int* m_idx = m_counts + ws;
  int* m_topk = m_idx + static_cast<std::size_t>(ws) * static_cast<std::size_t>(max_m);
  auto* m_weights = reinterpret_cast<float*>(
      m_topk + static_cast<std::size_t>(max_m) * static_cast<std::size_t>(k_top));

  if (static_cast<int>(threadIdx.x) < ws) {
    const int c = plan.send_counts[threadIdx.x];
    if (c < 0 || c > num_tokens) __trap();
    m_counts[threadIdx.x] = c;
  }
  __syncthreads();

  for (int dst = 0; dst < ws; ++dst) {
    const int cnt = m_counts[dst];
    const std::size_t base = static_cast<std::size_t>(dst) * static_cast<std::size_t>(max_m);
    for (int i = static_cast<int>(threadIdx.x); i < cnt; i += static_cast<int>(blockDim.x)) {
      const int tok = plan.send_token_idx[base + static_cast<std::size_t>(i)];
      if (tok < 0 || tok >= num_tokens) __trap();
      m_idx[base + static_cast<std::size_t>(i)] = tok;
    }
  }
  const std::size_t tk_total = static_cast<std::size_t>(num_tokens) * static_cast<std::size_t>(k_top);
  for (std::size_t i = threadIdx.x; i < tk_total; i += blockDim.x) {
    m_topk[i] = topk_idx[i];
    m_weights[i] = topk_weights[i];
  }
  __syncthreads();
}

__device__ __forceinline__ void moe_pull_peer_cta(const MoEDispatchChannel& ch,
                                                  const MoEDispatchRecv& recv, int src,
                                                  int local_cta, int ctas_per_peer) {
  const int me = ch.cfg.rank;
  const int ws = ch.cfg.world_size;
  const int max_m = ch.cfg.max_tokens_per_rank;
  const int k_top = ch.cfg.top_k;
  const std::size_t row_bytes = static_cast<std::size_t>(ch.cfg.hidden_dim) * 2u;

  const auto* r_counts = static_cast<const int*>(ch.meta.ptrs[src]);
  const int* r_idx = r_counts + ws;
  const int* r_topk = r_idx + static_cast<std::size_t>(ws) * static_cast<std::size_t>(max_m);
  const auto* r_weights = reinterpret_cast<const float*>(
      r_topk + static_cast<std::size_t>(max_m) * static_cast<std::size_t>(k_top));

  const int cnt = r_counts[me];
  if (cnt < 0 || cnt > max_m) __trap();
  if (local_cta == 0 && threadIdx.x == 0) {
    recv.recv_counts[src] = cnt;
  }

  const auto* src_base = static_cast<const std::uint8_t*>(ch.src_tokens.ptrs[src]);
  auto* dst_base = static_cast<std::uint8_t*>(recv.recv_tokens);
  const std::size_t src_slot_base = static_cast<std::size_t>(src) * static_cast<std::size_t>(max_m);
  const std::size_t me_idx_base = static_cast<std::size_t>(me) * static_cast<std::size_t>(max_m);

  for (int i = local_cta; i < cnt; i += ctas_per_peer) {
    const int src_tok = r_idx[me_idx_base + static_cast<std::size_t>(i)];
    if (src_tok < 0 || src_tok >= max_m) __trap();
    const std::size_t dst_slot = src_slot_base + static_cast<std::size_t>(i);
    get_bytes(dst_base + dst_slot * row_bytes,
              src_base + static_cast<std::size_t>(src_tok) * row_bytes, row_bytes, threadIdx.x,
              blockDim.x);
    if (static_cast<int>(threadIdx.x) < k_top) {
      const std::size_t k = threadIdx.x;
      recv.recv_topk_idx[dst_slot * static_cast<std::size_t>(k_top) + k] =
          r_topk[static_cast<std::size_t>(src_tok) * static_cast<std::size_t>(k_top) + k];
      recv.recv_topk_weights[dst_slot * static_cast<std::size_t>(k_top) + k] =
          r_weights[static_cast<std::size_t>(src_tok) * static_cast<std::size_t>(k_top) + k];
    }
  }
}

__global__ inline void moe_dispatch_ready_kernel(MoEDispatchChannel ch, MoERoutePlan plan,
                                                 const int* __restrict__ topk_idx,
                                                 const float* __restrict__ topk_weights,
                                                 const int* __restrict__ d_num_tokens,
                                                 std::uint64_t timeout_ns) {
  if (gridDim.x != 1 || gridDim.y != 1 || gridDim.z != 1 || blockDim.y != 1 || blockDim.z != 1 ||
      static_cast<int>(blockDim.x) < ch.cfg.world_size) {
    __trap();
  }
  moe_stage_meta_cta(ch, plan, topk_idx, topk_weights, d_num_tokens);
  const int me = ch.cfg.rank;
  const int ws = ch.cfg.world_size;
  if (ws > 1 && static_cast<int>(threadIdx.x) < ws && static_cast<int>(threadIdx.x) != me) {
    const int r = static_cast<int>(threadIdx.x);
    auto* local_ctrl = static_cast<ChannelCtrl*>(ch.ctrl.ptrs[me]);
    auto* peer_ctrl = static_cast<ChannelCtrl*>(ch.ctrl.ptrs[r]);
    const std::uint64_t e = local_ctrl->gpu_seq.value + 1ULL;
    const int s = static_cast<int>((e - 1ULL) & 1ULL);
    signal_sys(&peer_ctrl->ready[s][me].value, e);
    wait_sys(&local_ctrl->ready[s][r].value, e, timeout_ns);
  }
}

__global__ inline void moe_dispatch_pull_kernel(MoEDispatchChannel ch, MoEDispatchRecv recv,
                                                int ctas_per_peer) {
  if (ctas_per_peer <= 0) __trap();
  const int step = static_cast<int>(blockIdx.x) / ctas_per_peer;
  if (step >= ch.cfg.world_size) return;
  const int src = (ch.cfg.rank + step) % ch.cfg.world_size;
  moe_pull_peer_cta(ch, recv, src, static_cast<int>(blockIdx.x) % ctas_per_peer, ctas_per_peer);
}

__global__ inline void moe_dispatch_ack_kernel(MoEDispatchChannel ch, std::uint64_t timeout_ns) {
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

// Single-CTA fused low-latency Decode Dispatch (1 kernel launch total for M <= 8).
__global__ inline void moe_dispatch_fused_kernel(MoEDispatchChannel ch, MoERoutePlan plan,
                                                 const int* __restrict__ topk_idx,
                                                 const float* __restrict__ topk_weights,
                                                 const int* __restrict__ d_num_tokens,
                                                 MoEDispatchRecv recv, std::uint64_t timeout_ns) {
  if (gridDim.x != 1 || gridDim.y != 1 || gridDim.z != 1 || blockDim.y != 1 || blockDim.z != 1 ||
      static_cast<int>(blockDim.x) < ch.cfg.world_size) {
    __trap();
  }
  moe_stage_meta_cta(ch, plan, topk_idx, topk_weights, d_num_tokens);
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

  for (int step = 0; step < ws; ++step) {
    moe_pull_peer_cta(ch, recv, (me + step) % ws, 0, 1);
  }
  __syncthreads();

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

inline void launch_moe_dispatch(const MoEDispatchChannel& ch, const MoERoutePlan& plan,
                                const int* topk_idx, const float* topk_weights,
                                const int* d_num_tokens, const MoEDispatchRecv& recv,
                                cudaStream_t stream,
                                std::uint64_t timeout_ns = 5000000000ULL) {
  if (topk_idx == nullptr || topk_weights == nullptr || d_num_tokens == nullptr ||
      recv.recv_counts == nullptr || recv.recv_tokens == nullptr ||
      recv.recv_topk_idx == nullptr || recv.recv_topk_weights == nullptr ||
      (reinterpret_cast<std::uintptr_t>(recv.recv_counts) & 3u) != 0u ||
      (reinterpret_cast<std::uintptr_t>(recv.recv_tokens) & 15u) != 0u ||
      (reinterpret_cast<std::uintptr_t>(recv.recv_topk_idx) & 3u) != 0u ||
      (reinterpret_cast<std::uintptr_t>(recv.recv_topk_weights) & 3u) != 0u) {
    std::fprintf(stderr, "[minicomm][moe] FATAL launch_moe_dispatch: invalid args\n");
    std::fflush(stderr);
    std::abort();
  }
  const int me = ch.cfg.rank;
  const int ws = ch.cfg.world_size;
  const std::size_t recv_k_bytes = static_cast<std::size_t>(ws) *
                                   static_cast<std::size_t>(ch.cfg.max_tokens_per_rank) *
                                   static_cast<std::size_t>(ch.cfg.top_k) * sizeof(int);
  const std::uintptr_t out_lo[4] = {
      reinterpret_cast<std::uintptr_t>(recv.recv_counts),
      reinterpret_cast<std::uintptr_t>(recv.recv_tokens),
      reinterpret_cast<std::uintptr_t>(recv.recv_topk_idx),
      reinterpret_cast<std::uintptr_t>(recv.recv_topk_weights),
  };
  const std::size_t out_sz[4] = {
      static_cast<std::size_t>(ws) * sizeof(int),
      moe_recv_tokens_bytes(ch.cfg),
      recv_k_bytes,
      recv_k_bytes,
  };
  const std::uintptr_t ipc_lo[3] = {
      reinterpret_cast<std::uintptr_t>(ch.src_tokens.ptrs[me]),
      reinterpret_cast<std::uintptr_t>(ch.ctrl.ptrs[me]),
      reinterpret_cast<std::uintptr_t>(ch.meta.ptrs[me]),
  };
  const std::size_t ipc_sz[3] = {ch.src_tokens.bytes, ch.ctrl.bytes, ch.meta.bytes};
  for (int a = 0; a < 4; ++a) {
    for (int b = a + 1; b < 4; ++b) {
      if (out_lo[a] < out_lo[b] + out_sz[b] && out_lo[b] < out_lo[a] + out_sz[a]) {
        std::fprintf(stderr, "[minicomm][moe] FATAL launch_moe_dispatch: recv outputs overlap\n");
        std::fflush(stderr);
        std::abort();
      }
    }
    for (int c = 0; c < 3; ++c) {
      if (out_lo[a] < ipc_lo[c] + ipc_sz[c] && ipc_lo[c] < out_lo[a] + out_sz[a]) {
        std::fprintf(stderr, "[minicomm][moe] FATAL launch_moe_dispatch: recv overlaps IPC buf\n");
        std::fflush(stderr);
        std::abort();
      }
    }
  }

  if (ch.cfg.max_tokens_per_rank <= kMoEDecodeFusedMaxTokens) {
    moe_dispatch_fused_kernel<<<1, 256, 0, stream>>>(ch, plan, topk_idx, topk_weights, d_num_tokens,
                                                     recv, timeout_ns);
    return;
  }
  const int ctas_per_peer = (96 / ws > 0) ? (96 / ws) : 1;
  moe_dispatch_ready_kernel<<<1, 256, 0, stream>>>(ch, plan, topk_idx, topk_weights, d_num_tokens,
                                                   timeout_ns);
  moe_dispatch_pull_kernel<<<ws * ctas_per_peer, 256, 0, stream>>>(ch, recv, ctas_per_peer);
  moe_dispatch_ack_kernel<<<1, 32, 0, stream>>>(ch, timeout_ns);
}

#endif  // defined(__CUDACC__)

}  // namespace minicomm
