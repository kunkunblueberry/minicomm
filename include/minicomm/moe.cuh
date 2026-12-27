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
inline constexpr int kMoEDecodeFusedMaxTokens = 1;

// Pure MoE problem geometry POD (16 B; zero duplicated rank/world_size — topology lives in CommGroup).
struct MoEShape {
  int num_experts;
  int top_k;
  int hidden_dim;
  int max_tokens;
};

static_assert(sizeof(MoEShape) == 16, "MoEShape must be 16 bytes");
static_assert(std::is_trivially_copyable_v<MoEShape>, "MoEShape must be trivially copyable POD");

inline void validate_moe_shape(const CommGroup& g, const MoEShape& s) noexcept {
  const bool ok = (valid_group(g) && s.num_experts > 0 && (s.num_experts % g.world_size) == 0 &&
                   s.top_k >= 1 && s.top_k <= kMaxMoETopK && s.top_k <= s.num_experts &&
                   s.hidden_dim > 0 && (s.hidden_dim % 8) == 0 && s.max_tokens > 0);
  if (!ok) {
    std::fprintf(stderr,
                 "[minicomm][moe] FATAL invalid MoEShape (W=%d r=%d E=%d K=%d H=%d M=%d)\n",
                 g.world_size, g.rank, s.num_experts, s.top_k, s.hidden_dim, s.max_tokens);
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

// Non-owning POD view over caller-owned local Dispatch receive buffers.
struct MoEDispatchRecv {
  int* recv_counts;          // [W]
  void* recv_tokens;         // [W * M * H] BF16 (16B aligned)
  int* recv_topk_idx;        // [W * M * K]
  float* recv_topk_weights;  // [W * M * K]
};

static_assert(std::is_trivially_copyable_v<MoEDispatchRecv>,
              "MoEDispatchRecv must be trivially copyable POD");

inline std::size_t moe_route_plan_bytes(const CommGroup& g, const MoEShape& s) noexcept {
  validate_moe_shape(g, s);
  const std::size_t w = static_cast<std::size_t>(g.world_size);
  const std::size_t m = static_cast<std::size_t>(s.max_tokens);
  return (w + 2u * w * m) * sizeof(int);
}

inline MoERoutePlan make_moe_route_plan(const CommGroup& g, const MoEShape& s, void* dev_buf,
                                        std::size_t buf_bytes) noexcept {
  const std::size_t need = moe_route_plan_bytes(g, s);
  if (dev_buf == nullptr || buf_bytes < need ||
      (reinterpret_cast<std::uintptr_t>(dev_buf) & 3u) != 0u) {
    std::fprintf(stderr, "[minicomm][moe] FATAL make_moe_route_plan: invalid buffer\n");
    std::fflush(stderr);
    std::abort();
  }
  const std::size_t w = static_cast<std::size_t>(g.world_size);
  const std::size_t m = static_cast<std::size_t>(s.max_tokens);
  auto* base = static_cast<int*>(dev_buf);
  return MoERoutePlan{base, base + w, base + w + w * m};
}

// Sender IPC metadata layout: send_counts[W] | send_token_idx[W*M] | topk_idx[M*K] | weights[M*K].
inline std::size_t moe_dispatch_meta_bytes(const CommGroup& g, const MoEShape& s) noexcept {
  validate_moe_shape(g, s);
  const std::size_t w = static_cast<std::size_t>(g.world_size);
  const std::size_t m = static_cast<std::size_t>(s.max_tokens);
  const std::size_t k = static_cast<std::size_t>(s.top_k);
  return (w + w * m + 2u * m * k) * sizeof(int);
}

inline std::size_t moe_token_row_bytes(const MoEShape& s) noexcept {
  return static_cast<std::size_t>(s.hidden_dim) * 2u;  // BF16 = 2B/elem, H%8==0 -> 16B aligned
}

inline std::size_t moe_src_tokens_bytes(const CommGroup& g, const MoEShape& s) noexcept {
  validate_moe_shape(g, s);
  return static_cast<std::size_t>(s.max_tokens) * moe_token_row_bytes(s);
}

inline std::size_t moe_recv_tokens_bytes(const CommGroup& g, const MoEShape& s) noexcept {
  return static_cast<std::size_t>(g.world_size) * moe_src_tokens_bytes(g, s);
}

#if defined(__CUDACC__)

// Single-CTA local dedup kernel (Graph-capturable via fixed `d_num_tokens`); traps on OOB or dup.
__global__ inline void moe_build_route_plan_kernel(CommGroup g, MoEShape s,
                                                   const int* __restrict__ topk_idx,
                                                   const int* __restrict__ d_num_tokens,
                                                   MoERoutePlan plan) {
  if (gridDim.x != 1 || gridDim.y != 1 || gridDim.z != 1 || blockDim.y != 1 || blockDim.z != 1 ||
      static_cast<int>(blockDim.x) < g.world_size) {
    __trap();
  }
  __shared__ int s_num_tokens;
  if (threadIdx.x == 0) {
    const int t = *d_num_tokens;
    if (t < 0 || t > s.max_tokens) __trap();
    s_num_tokens = t;
  }
  if (static_cast<int>(threadIdx.x) < g.world_size) {
    plan.send_counts[threadIdx.x] = 0;
  }
  __syncthreads();

  const int ws = g.world_size;
  const int e_per_rank = s.num_experts / ws;
  const std::size_t n_tok = static_cast<std::size_t>(s_num_tokens);
  for (std::size_t t = threadIdx.x; t < n_tok; t += blockDim.x) {
    int seen[kMaxMoETopK];
    std::uint32_t rank_mask = 0u;
    const int* row = topk_idx + t * static_cast<std::size_t>(s.top_k);
    for (int k = 0; k < s.top_k; ++k) {
      const int eid = row[k];
      if (eid < 0 || eid >= s.num_experts) __trap();
      for (int j = 0; j < k; ++j) {
        if (seen[j] == eid) __trap();
      }
      seen[k] = eid;
      rank_mask |= (1u << static_cast<unsigned>(eid / e_per_rank));
    }
    int* dst_slots = plan.token_dst_slot + t * static_cast<std::size_t>(ws);
    for (int dst = 0; dst < ws; ++dst) {
      if ((rank_mask & (1u << static_cast<unsigned>(dst))) != 0u) {
        const int slot = atomicAdd(&plan.send_counts[dst], 1);
        plan.send_token_idx[static_cast<std::size_t>(dst) * static_cast<std::size_t>(s.max_tokens) +
                            static_cast<std::size_t>(slot)] = static_cast<int>(t);
        dst_slots[dst] = slot;
      } else {
        dst_slots[dst] = -1;
      }
    }
  }
}

inline void launch_moe_route_plan(const CommGroup& g, const MoEShape& s, const int* topk_idx,
                                  const int* d_num_tokens, const MoERoutePlan& plan,
                                  cudaStream_t stream) {
  validate_moe_shape(g, s);
  if (topk_idx == nullptr || d_num_tokens == nullptr || plan.send_counts == nullptr ||
      plan.send_token_idx == nullptr || plan.token_dst_slot == nullptr) {
    std::fprintf(stderr, "[minicomm][moe] FATAL launch_moe_route_plan: null pointer\n");
    std::fflush(stderr);
    std::abort();
  }
  moe_build_route_plan_kernel<<<1, 256, 0, stream>>>(g, s, topk_idx, d_num_tokens, plan);
}

__device__ __forceinline__ void moe_stage_meta_cta(const CommGroup& g, const MoEShape& s,
                                                   const PeerMem& meta, const MoERoutePlan& plan,
                                                   const int* __restrict__ topk_idx,
                                                   const float* __restrict__ topk_weights,
                                                   const int* __restrict__ d_num_tokens) {
  const int ws = g.world_size;
  __shared__ int s_num_tokens;
  if (threadIdx.x == 0) {
    const int t = *d_num_tokens;
    if (t < 0 || t > s.max_tokens) __trap();
    s_num_tokens = t;
  }
  __syncthreads();
  const int num_tokens = s_num_tokens;

  auto* m_counts = static_cast<int*>(meta.ptrs[g.rank]);
  int* m_idx = m_counts + ws;
  int* m_topk = m_idx + static_cast<std::size_t>(ws) * static_cast<std::size_t>(s.max_tokens);
  auto* m_weights = reinterpret_cast<float*>(
      m_topk + static_cast<std::size_t>(s.max_tokens) * static_cast<std::size_t>(s.top_k));

  if (static_cast<int>(threadIdx.x) < ws) {
    const int c = plan.send_counts[threadIdx.x];
    if (c < 0 || c > num_tokens) __trap();
    m_counts[threadIdx.x] = c;
  }
  __syncthreads();

  for (int dst = 0; dst < ws; ++dst) {
    const int cnt = m_counts[dst];
    const std::size_t base = static_cast<std::size_t>(dst) * static_cast<std::size_t>(s.max_tokens);
    for (int i = static_cast<int>(threadIdx.x); i < cnt; i += static_cast<int>(blockDim.x)) {
      const int tok = plan.send_token_idx[base + static_cast<std::size_t>(i)];
      if (tok < 0 || tok >= num_tokens) __trap();
      m_idx[base + static_cast<std::size_t>(i)] = tok;
    }
  }
  const std::size_t tk_total =
      static_cast<std::size_t>(num_tokens) * static_cast<std::size_t>(s.top_k);
  for (std::size_t i = threadIdx.x; i < tk_total; i += blockDim.x) {
    m_topk[i] = topk_idx[i];
    m_weights[i] = topk_weights[i];
  }
  __syncthreads();
}

__device__ __forceinline__ void moe_pull_peer_cta(const CommGroup& g, const MoEShape& s,
                                                  const PeerMem& src_tokens, const PeerMem& meta,
                                                  const MoEDispatchRecv& recv, int src,
                                                  int local_cta, int ctas_per_peer) {
  const int me = g.rank;
  const int ws = g.world_size;
  const std::size_t row_bytes = static_cast<std::size_t>(s.hidden_dim) * 2u;

  const auto* r_counts = static_cast<const int*>(meta.ptrs[src]);
  const int* r_idx = r_counts + ws;
  const int* r_topk = r_idx + static_cast<std::size_t>(ws) * static_cast<std::size_t>(s.max_tokens);
  const auto* r_weights = reinterpret_cast<const float*>(
      r_topk + static_cast<std::size_t>(s.max_tokens) * static_cast<std::size_t>(s.top_k));

  const int cnt = r_counts[me];
  if (cnt < 0 || cnt > s.max_tokens) __trap();
  if (local_cta == 0 && threadIdx.x == 0) {
    recv.recv_counts[src] = cnt;
  }

  const auto* src_base = static_cast<const std::uint8_t*>(src_tokens.ptrs[src]);
  auto* dst_base = static_cast<std::uint8_t*>(recv.recv_tokens);
  const std::size_t src_slot_base =
      static_cast<std::size_t>(src) * static_cast<std::size_t>(s.max_tokens);
  const std::size_t me_idx_base =
      static_cast<std::size_t>(me) * static_cast<std::size_t>(s.max_tokens);

  for (int i = local_cta; i < cnt; i += ctas_per_peer) {
    const int src_tok = r_idx[me_idx_base + static_cast<std::size_t>(i)];
    if (src_tok < 0 || src_tok >= s.max_tokens) __trap();
    const std::size_t dst_slot = src_slot_base + static_cast<std::size_t>(i);
    get_bytes(dst_base + dst_slot * row_bytes,
              src_base + static_cast<std::size_t>(src_tok) * row_bytes, row_bytes, threadIdx.x,
              blockDim.x);
    if (static_cast<int>(threadIdx.x) < s.top_k) {
      const std::size_t k = threadIdx.x;
      recv.recv_topk_idx[dst_slot * static_cast<std::size_t>(s.top_k) + k] =
          r_topk[static_cast<std::size_t>(src_tok) * static_cast<std::size_t>(s.top_k) + k];
      recv.recv_topk_weights[dst_slot * static_cast<std::size_t>(s.top_k) + k] =
          r_weights[static_cast<std::size_t>(src_tok) * static_cast<std::size_t>(s.top_k) + k];
    }
  }
}

__global__ inline void moe_dispatch_ready_kernel(CommGroup g, PeerCtrl ctrl, MoEShape s,
                                                 PeerMem meta, MoERoutePlan plan,
                                                 const int* __restrict__ topk_idx,
                                                 const float* __restrict__ topk_weights,
                                                 const int* __restrict__ d_num_tokens,
                                                 std::uint64_t timeout_ns) {
  if (gridDim.x != 1 || gridDim.y != 1 || gridDim.z != 1 || blockDim.y != 1 || blockDim.z != 1 ||
      static_cast<int>(blockDim.x) < g.world_size) {
    __trap();
  }
  moe_stage_meta_cta(g, s, meta, plan, topk_idx, topk_weights, d_num_tokens);
  const int r = static_cast<int>(threadIdx.x);
  if (g.world_size > 1 && r < g.world_size && r != g.rank) {
    ChannelCtrl* local_ctrl = ctrl.ptrs[g.rank];
    const std::uint64_t e = local_ctrl->gpu_seq.value + 1ULL;
    const int slot = (ctrl.depth == 2) ? static_cast<int>((e - 1ULL) & 1ULL) : 0;
    signal_sys(&ctrl.ptrs[r]->ready[slot][g.rank].value, e);
    wait_sys(&local_ctrl->ready[slot][r].value, e, timeout_ns);
  }
}

__global__ inline void moe_dispatch_pull_kernel(CommGroup g, MoEShape s, PeerMem src_tokens,
                                                PeerMem meta, MoEDispatchRecv recv,
                                                int ctas_per_peer) {
  if (ctas_per_peer <= 0) __trap();
  const int step = static_cast<int>(blockIdx.x) / ctas_per_peer;
  if (step >= g.world_size) return;
  const int src = (g.rank + step) % g.world_size;
  moe_pull_peer_cta(g, s, src_tokens, meta, recv, src, static_cast<int>(blockIdx.x) % ctas_per_peer,
                    ctas_per_peer);
}

__global__ inline void moe_dispatch_ack_kernel(CommGroup g, PeerCtrl ctrl,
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

// Single-CTA fused low-latency Decode Dispatch (1 kernel launch total for M <= 1).
__global__ inline void moe_dispatch_fused_kernel(CommGroup g, PeerCtrl ctrl, MoEShape s,
                                                 PeerMem src_tokens, PeerMem meta,
                                                 MoERoutePlan plan,
                                                 const int* __restrict__ topk_idx,
                                                 const float* __restrict__ topk_weights,
                                                 const int* __restrict__ d_num_tokens,
                                                 MoEDispatchRecv recv, std::uint64_t timeout_ns) {
  if (gridDim.x != 1 || gridDim.y != 1 || gridDim.z != 1 || blockDim.y != 1 || blockDim.z != 1 ||
      static_cast<int>(blockDim.x) < g.world_size) {
    __trap();
  }
  moe_stage_meta_cta(g, s, meta, plan, topk_idx, topk_weights, d_num_tokens);
  ChannelCtrl* local_ctrl = ctrl.ptrs[g.rank];
  const std::uint64_t e = local_ctrl->gpu_seq.value + 1ULL;
  const int slot = (ctrl.depth == 2) ? static_cast<int>((e - 1ULL) & 1ULL) : 0;
  const int r = static_cast<int>(threadIdx.x);
  if (g.world_size > 1 && r < g.world_size && r != g.rank) {
    signal_sys(&ctrl.ptrs[r]->ready[slot][g.rank].value, e);
    wait_sys(&local_ctrl->ready[slot][r].value, e, timeout_ns);
  }
  __syncthreads();

  for (int step = 0; step < g.world_size; ++step) {
    moe_pull_peer_cta(g, s, src_tokens, meta, recv, (g.rank + step) % g.world_size, 0, 1);
  }
  __syncthreads();

  if (g.world_size > 1 && r < g.world_size && r != g.rank) {
    signal_sys(&ctrl.ptrs[r]->ack[slot][g.rank].value, e);
    wait_sys(&local_ctrl->ack[slot][r].value, e, timeout_ns);
  }
  __syncthreads();
  if (threadIdx.x == 0) {
    local_ctrl->gpu_seq.value = e;
  }
}

inline void launch_moe_dispatch(const CommGroup& g, const PeerCtrl& ctrl, const MoEShape& s,
                                const PeerMem& src_tokens, const PeerMem& meta,
                                const MoERoutePlan& plan, const int* topk_idx,
                                const float* topk_weights, const int* d_num_tokens,
                                const MoEDispatchRecv& recv, cudaStream_t stream,
                                std::uint64_t timeout_ns = 5000000000ULL) {
  validate_moe_shape(g, s);
  validate_peer_mem_disjoint_ctrl(g, src_tokens, ctrl, moe_src_tokens_bytes(g, s), 15u);
  validate_peer_mem_disjoint_ctrl(g, meta, ctrl, moe_dispatch_meta_bytes(g, s), 3u);
  for (int r = 0; r < g.world_size; ++r) {
    const std::uintptr_t s_lo = reinterpret_cast<std::uintptr_t>(src_tokens.ptrs[r]);
    const std::uintptr_t m_lo = reinterpret_cast<std::uintptr_t>(meta.ptrs[r]);
    if (s_lo < m_lo + meta.bytes && m_lo < s_lo + src_tokens.bytes) {
      std::fprintf(stderr, "[minicomm][moe] FATAL launch_moe_dispatch: src_tokens overlaps meta\n");
      std::fflush(stderr);
      std::abort();
    }
  }
  if (plan.send_counts == nullptr || plan.send_token_idx == nullptr ||
      topk_idx == nullptr || topk_weights == nullptr || d_num_tokens == nullptr ||
      recv.recv_counts == nullptr || recv.recv_tokens == nullptr ||
      recv.recv_topk_idx == nullptr || recv.recv_topk_weights == nullptr ||
      (reinterpret_cast<std::uintptr_t>(plan.send_counts) & 3u) != 0u ||
      (reinterpret_cast<std::uintptr_t>(plan.send_token_idx) & 3u) != 0u ||
      (reinterpret_cast<std::uintptr_t>(topk_idx) & 3u) != 0u ||
      (reinterpret_cast<std::uintptr_t>(topk_weights) & 3u) != 0u ||
      (reinterpret_cast<std::uintptr_t>(d_num_tokens) & 3u) != 0u ||
      (reinterpret_cast<std::uintptr_t>(recv.recv_counts) & 3u) != 0u ||
      (reinterpret_cast<std::uintptr_t>(recv.recv_tokens) & 15u) != 0u ||
      (reinterpret_cast<std::uintptr_t>(recv.recv_topk_idx) & 3u) != 0u ||
      (reinterpret_cast<std::uintptr_t>(recv.recv_topk_weights) & 3u) != 0u) {
    std::fprintf(stderr, "[minicomm][moe] FATAL launch_moe_dispatch: invalid args\n");
    std::fflush(stderr);
    std::abort();
  }
  const int ws = g.world_size;
  const std::size_t recv_k_bytes = static_cast<std::size_t>(ws) *
                                   static_cast<std::size_t>(s.max_tokens) *
                                   static_cast<std::size_t>(s.top_k) * sizeof(int);
  const std::uintptr_t out_lo[4] = {
      reinterpret_cast<std::uintptr_t>(recv.recv_counts),
      reinterpret_cast<std::uintptr_t>(recv.recv_tokens),
      reinterpret_cast<std::uintptr_t>(recv.recv_topk_idx),
      reinterpret_cast<std::uintptr_t>(recv.recv_topk_weights),
  };
  const std::size_t out_sz[4] = {
      static_cast<std::size_t>(ws) * sizeof(int),
      moe_recv_tokens_bytes(g, s),
      recv_k_bytes,
      recv_k_bytes,
  };
  for (int a = 0; a < 4; ++a) {
    for (int b = a + 1; b < 4; ++b) {
      if (out_lo[a] < out_lo[b] + out_sz[b] && out_lo[b] < out_lo[a] + out_sz[a]) {
        std::fprintf(stderr, "[minicomm][moe] FATAL launch_moe_dispatch: recv outputs overlap\n");
        std::fflush(stderr);
        std::abort();
      }
    }
    for (int r = 0; r < ws; ++r) {
      const std::uintptr_t ipc_lo[3] = {
          reinterpret_cast<std::uintptr_t>(src_tokens.ptrs[r]),
          reinterpret_cast<std::uintptr_t>(ctrl.ptrs[r]),
          reinterpret_cast<std::uintptr_t>(meta.ptrs[r]),
      };
      const std::size_t ipc_sz[3] = {src_tokens.bytes, ctrl.bytes, meta.bytes};
      for (int c = 0; c < 3; ++c) {
        if (out_lo[a] < ipc_lo[c] + ipc_sz[c] && ipc_lo[c] < out_lo[a] + out_sz[a]) {
          std::fprintf(stderr, "[minicomm][moe] FATAL launch_moe_dispatch: recv overlaps IPC\n");
          std::fflush(stderr);
          std::abort();
        }
      }
    }
  }

  if (s.max_tokens <= kMoEDecodeFusedMaxTokens) {
    moe_dispatch_fused_kernel<<<1, 256, 0, stream>>>(g, ctrl, s, src_tokens, meta, plan, topk_idx,
                                                     topk_weights, d_num_tokens, recv, timeout_ns);
    return;
  }
  const int ctas_per_peer = (96 / ws > 0) ? (96 / ws) : 1;
  moe_dispatch_ready_kernel<<<1, 256, 0, stream>>>(g, ctrl, s, meta, plan, topk_idx, topk_weights,
                                                   d_num_tokens, timeout_ns);
  moe_dispatch_pull_kernel<<<ws * ctas_per_peer, 256, 0, stream>>>(g, s, src_tokens, meta, recv,
                                                                   ctas_per_peer);
  moe_dispatch_ack_kernel<<<1, 32, 0, stream>>>(g, ctrl, timeout_ns);
}

#endif  // defined(__CUDACC__)

}  // namespace minicomm
