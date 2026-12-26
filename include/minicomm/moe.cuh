#pragma once

#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <type_traits>

#include "minicomm/resources.hpp"

namespace minicomm {

inline constexpr int kMaxMoETopK = 16;

// Fixed-capacity MoE geometry POD validated once at setup time.
// Invariants:
//   - 1 <= world_size <= kMaxRanks, 0 <= rank < world_size
//   - num_experts > 0 && (num_experts % world_size) == 0
//   - 1 <= top_k <= kMaxMoETopK
//   - hidden_dim > 0 && (hidden_dim % 8) == 0 (16B-aligned BF16 rows)
//   - max_tokens_per_rank > 0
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
// Fixed-slot layout (M = cfg.max_tokens_per_rank, W = cfg.world_size):
//   - send_counts[W]:             unique tokens routed from local rank to each dst rank
//   - send_token_idx[dst*M + i]:  local token index for i in [0, send_counts[dst])
//   - token_dst_slot[t*W + dst]:  compact slot index i in [0, send_counts[dst]) or -1 if absent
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

// Single-CTA local deduplication kernel (CUDA Graph-capturable via fixed-address `d_num_tokens`):
//   - Traps if `*d_num_tokens < 0 || *d_num_tokens > M`.
//   - Traps if any `topk_idx[t*K + k]` is out of `[0, E)` or duplicated within the same token `t`.
//   - Preserves multiple distinct experts on the SAME destination rank while deduplicating each
//     `(token, dst_rank)` pair to at most ONE entry in `send_token_idx[dst*M + slot]`.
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

#endif  // defined(__CUDACC__)

}  // namespace minicomm
