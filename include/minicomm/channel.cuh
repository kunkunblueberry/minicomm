#pragma once

#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <type_traits>

#include "minicomm/p2p.cuh"
#include "minicomm/resources.hpp"

namespace minicomm {

inline constexpr int kMaxRingDepth = 2;

// 128B-aligned device-resident control block for zero-host-sync cross-round slot reuse.
//   - gpu_seq:       monotonically incremented by a single writer after all readers finish.
//   - ready[s][src]: written by peer `src` after pushing payload into slot `s`.
//   - ack[s][dst]:   written by peer `dst` after finishing all reads from slot `s`.
struct alignas(128) ChannelCtrl {
  SignalSlot gpu_seq;
  SignalSlot ready[kMaxRingDepth][kMaxRanks];
  SignalSlot ack[kMaxRingDepth][kMaxRanks];
};

static_assert(sizeof(ChannelCtrl) == 4224, "ChannelCtrl must be 128 + 2*8*128 + 2*8*128 = 4224 B");
static_assert(std::is_trivially_copyable_v<ChannelCtrl>,
              "ChannelCtrl must be trivially copyable POD");

// Orthogonal synchronization control-block address book (80 B: ptrs + registered bytes + fixed depth).
struct PeerCtrl {
  ChannelCtrl* ptrs[kMaxRanks];
  std::size_t bytes;
  int depth;
};

static_assert(std::is_trivially_copyable_v<PeerCtrl>, "PeerCtrl must be trivially copyable POD");

inline bool valid_group(const CommGroup& g) noexcept {
  return g.world_size >= 1 && g.world_size <= kMaxRanks && g.rank >= 0 && g.rank < g.world_size;
}

inline PeerCtrl make_peer_ctrl(const CommGroup& g, const PeerMem& ctrl_mem,
                               int depth = 2) noexcept {
  bool ok = valid_group(g) && (depth == 1 || depth == 2) && ctrl_mem.bytes >= sizeof(ChannelCtrl);
  PeerCtrl pc{};
  pc.bytes = ctrl_mem.bytes;
  pc.depth = depth;
  for (int r = 0; ok && r < g.world_size; ++r) {
    if (ctrl_mem.ptrs[r] == nullptr ||
        (reinterpret_cast<std::uintptr_t>(ctrl_mem.ptrs[r]) & (alignof(ChannelCtrl) - 1)) != 0u) {
      ok = false;
      break;
    }
    pc.ptrs[r] = static_cast<ChannelCtrl*>(ctrl_mem.ptrs[r]);
  }
  if (!ok) {
    std::fprintf(stderr, "[minicomm][channel] FATAL make_peer_ctrl: invalid group/ctrl_mem/depth\n");
    std::fflush(stderr);
    std::abort();
  }
  return pc;
}

inline void validate_peer_mem_disjoint_ctrl(const CommGroup& g, const PeerMem& mem,
                                            const PeerCtrl& ctrl, std::size_t min_bytes,
                                            std::size_t align_mask = 0u) noexcept {
  bool ok = valid_group(g) && (ctrl.depth == 1 || ctrl.depth == 2) &&
            ctrl.bytes >= sizeof(ChannelCtrl) && mem.bytes >= min_bytes;
  for (int r = 0; ok && r < g.world_size; ++r) {
    if (mem.ptrs[r] == nullptr || ctrl.ptrs[r] == nullptr ||
        (reinterpret_cast<std::uintptr_t>(mem.ptrs[r]) & align_mask) != 0u ||
        (reinterpret_cast<std::uintptr_t>(ctrl.ptrs[r]) & (alignof(ChannelCtrl) - 1)) != 0u) {
      ok = false;
      break;
    }
    const std::uintptr_t d_lo = reinterpret_cast<std::uintptr_t>(mem.ptrs[r]);
    const std::uintptr_t d_hi = d_lo + mem.bytes;
    const std::uintptr_t c_lo = reinterpret_cast<std::uintptr_t>(ctrl.ptrs[r]);
    const std::uintptr_t c_hi = c_lo + ctrl.bytes;
    if (d_lo < c_hi && c_lo < d_hi) {
      ok = false;
      break;
    }
  }
  if (!ok) {
    std::fprintf(stderr, "[minicomm][channel] FATAL invalid PeerMem or overlap with PeerCtrl\n");
    std::fflush(stderr);
    std::abort();
  }
}

#if defined(__CUDACC__)

__device__ __forceinline__ std::uint64_t ctrl_current_epoch(const CommGroup& g,
                                                            const PeerCtrl& ctrl) {
  return ctrl.ptrs[g.rank]->gpu_seq.value + 1ULL;
}

__device__ __forceinline__ int ctrl_slot_index(std::uint64_t epoch, int depth) {
  return static_cast<int>((epoch - 1ULL) % static_cast<std::uint64_t>(depth));
}

__host__ __device__ __forceinline__ std::size_t ring_slot_stride(std::size_t buf_bytes,
                                                                 int world_size, int depth,
                                                                 std::size_t align_mask = 0u) {
  const std::size_t total_slots =
      static_cast<std::size_t>(depth) * static_cast<std::size_t>(world_size);
  return (buf_bytes / total_slots) & ~align_mask;
}

__device__ __forceinline__ std::uint8_t* ring_slot_ptr(const PeerMem& data, int world_size,
                                                       std::size_t slot_peer_stride,
                                                       int target_rank, int slot, int src_rank) {
  const std::size_t idx = static_cast<std::size_t>(slot) * static_cast<std::size_t>(world_size) +
                          static_cast<std::size_t>(src_rank);
  return static_cast<std::uint8_t*>(data.ptrs[target_rank]) + idx * slot_peer_stride;
}

// Phase 1: Before writing slot `s` for epoch `e`, wait until every peer `dst` has acked `e - depth`.
__global__ inline void channel_wait_ack_kernel(CommGroup g, PeerCtrl ctrl,
                                               std::uint64_t timeout_ns) {
  const int r = static_cast<int>(threadIdx.x);
  if (blockIdx.x != 0 || r >= g.world_size || r == g.rank) return;
  const std::uint64_t e = ctrl_current_epoch(g, ctrl);
  const std::uint64_t d = static_cast<std::uint64_t>(ctrl.depth);
  if (e <= d) return;
  const int s = ctrl_slot_index(e, ctrl.depth);
  wait_sys(&ctrl.ptrs[g.rank]->ack[s][r].value, e - d, timeout_ns);
}

// Phase 2: After prior stream kernels finish pushing payload into slot `s`, publish ready = e.
__global__ inline void channel_publish_ready_kernel(CommGroup g, PeerCtrl ctrl) {
  const int dst = static_cast<int>(threadIdx.x);
  if (blockIdx.x != 0 || dst >= g.world_size || dst == g.rank) return;
  const std::uint64_t e = ctrl_current_epoch(g, ctrl);
  const int s = ctrl_slot_index(e, ctrl.depth);
  signal_sys(&ctrl.ptrs[dst]->ready[s][g.rank].value, e);
}

// Phase 3: Wait until every peer `src` has published ready >= e for slot `s`.
__global__ inline void channel_wait_ready_kernel(CommGroup g, PeerCtrl ctrl,
                                                 std::uint64_t timeout_ns) {
  const int src = static_cast<int>(threadIdx.x);
  if (blockIdx.x != 0 || src >= g.world_size || src == g.rank) return;
  const std::uint64_t e = ctrl_current_epoch(g, ctrl);
  const int s = ctrl_slot_index(e, ctrl.depth);
  wait_sys(&ctrl.ptrs[g.rank]->ready[s][src].value, e, timeout_ns);
}

// Phase 4: After all local consumers finish reading slot `s`, return ack = e to every peer `src`.
__global__ inline void channel_send_ack_kernel(CommGroup g, PeerCtrl ctrl) {
  const int src = static_cast<int>(threadIdx.x);
  if (blockIdx.x != 0 || src >= g.world_size || src == g.rank) return;
  const std::uint64_t e = ctrl_current_epoch(g, ctrl);
  const int s = ctrl_slot_index(e, ctrl.depth);
  signal_sys(&ctrl.ptrs[src]->ack[s][g.rank].value, e);
}

// Phase 5: Single writer advances `gpu_seq` after all phase readers on this stream have completed.
__global__ inline void channel_advance_seq_kernel(CommGroup g, PeerCtrl ctrl) {
  if (blockIdx.x != 0 || threadIdx.x != 0) return;
  ChannelCtrl* local = ctrl.ptrs[g.rank];
  local->gpu_seq.value = local->gpu_seq.value + 1ULL;
}

// Multi-CTA Push for all peers (including local self-copy to `local_dst + me * peer_bytes`).
__global__ inline void channel_push_all_kernel(CommGroup g, PeerCtrl ctrl, PeerMem data,
                                               std::size_t slot_peer_stride, const void* local_src,
                                               void* local_dst, std::size_t peer_bytes,
                                               int ctas_per_peer) {
  if (peer_bytes > slot_peer_stride || ctas_per_peer <= 0) __trap();
  const int dst = static_cast<int>(blockIdx.x) / ctas_per_peer;
  if (dst >= g.world_size) return;
  const int local_cta = static_cast<int>(blockIdx.x) % ctas_per_peer;
  const std::uint32_t tid = static_cast<std::uint32_t>(local_cta) * blockDim.x + threadIdx.x;
  const std::uint32_t nthreads = static_cast<std::uint32_t>(ctas_per_peer) * blockDim.x;

  const int me = g.rank;
  const auto* src_slice =
      static_cast<const std::uint8_t*>(local_src) + static_cast<std::size_t>(dst) * peer_bytes;
  if (dst == me) {
    auto* dst_slice =
        static_cast<std::uint8_t*>(local_dst) + static_cast<std::size_t>(me) * peer_bytes;
    if (dst_slice != src_slice) {
      put_bytes(dst_slice, src_slice, peer_bytes, tid, nthreads);
    }
    return;
  }
  const std::uint64_t e = ctrl_current_epoch(g, ctrl);
  const int s = ctrl_slot_index(e, ctrl.depth);
  put_bytes(ring_slot_ptr(data, g.world_size, slot_peer_stride, dst, s, me), src_slice, peer_bytes,
            tid, nthreads);
}

// Multi-CTA local consume from remote peers' incoming slots into `local_dst + src * peer_bytes`.
__global__ inline void channel_consume_all_kernel(CommGroup g, PeerCtrl ctrl, PeerMem data,
                                                  std::size_t slot_peer_stride, void* local_dst,
                                                  std::size_t peer_bytes, int ctas_per_peer) {
  if (peer_bytes > slot_peer_stride || ctas_per_peer <= 0) __trap();
  const int src = static_cast<int>(blockIdx.x) / ctas_per_peer;
  if (src >= g.world_size || src == g.rank) return;
  const int local_cta = static_cast<int>(blockIdx.x) % ctas_per_peer;
  const std::uint32_t tid = static_cast<std::uint32_t>(local_cta) * blockDim.x + threadIdx.x;
  const std::uint32_t nthreads = static_cast<std::uint32_t>(ctas_per_peer) * blockDim.x;

  const int me = g.rank;
  const std::uint64_t e = ctrl_current_epoch(g, ctrl);
  const int s = ctrl_slot_index(e, ctrl.depth);
  auto* dst_slice =
      static_cast<std::uint8_t*>(local_dst) + static_cast<std::size_t>(src) * peer_bytes;
  put_bytes(dst_slice, ring_slot_ptr(data, g.world_size, slot_peer_stride, me, s, src), peer_bytes,
            tid, nthreads);
}

// Stream-ordered, CUDA Graph-capturable Simple all-to-all exchange using GPU-resident `gpu_seq`.
// Slot stride is derived deterministically from `data.bytes / (ctrl.depth * g.world_size)` so
// callers cannot change stride mid-flight across rounds and alias unread slots.
inline void launch_simple_exchange(const CommGroup& g, const PeerCtrl& ctrl, const PeerMem& data,
                                   const void* local_src, void* local_dst, std::size_t peer_bytes,
                                   cudaStream_t stream, std::uint64_t timeout_ns = 5000000000ULL,
                                   int ctas_per_peer = 8) {
  const bool valid_depth = (ctrl.depth == 1 || ctrl.depth == 2);
  if (!valid_group(g) || !valid_depth || ctas_per_peer <= 0 || ctas_per_peer > 65535) {
    std::fprintf(stderr, "[minicomm][channel] FATAL launch_simple_exchange: invalid args\n");
    std::fflush(stderr);
    std::abort();
  }
  const std::size_t slot_peer_stride = ring_slot_stride(data.bytes, g.world_size, ctrl.depth);
  if (slot_peer_stride == 0 || peer_bytes > slot_peer_stride) {
    std::fprintf(stderr, "[minicomm][channel] FATAL launch_simple_exchange: peer_bytes OOB\n");
    std::fflush(stderr);
    std::abort();
  }
  validate_peer_mem_disjoint_ctrl(
      g, data, ctrl, static_cast<std::size_t>(ctrl.depth) * g.world_size * slot_peer_stride);
  const int ws = g.world_size;
  if (peer_bytes > 0 && local_src != local_dst) {
    const std::size_t total_io = static_cast<std::size_t>(ws) * peer_bytes;
    const std::uintptr_t s_lo = reinterpret_cast<std::uintptr_t>(local_src);
    const std::uintptr_t d_lo = reinterpret_cast<std::uintptr_t>(local_dst);
    if (s_lo < d_lo + total_io && d_lo < s_lo + total_io) {
      std::fprintf(stderr, "[minicomm][channel] FATAL launch_simple_exchange: partial overlap\n");
      std::fflush(stderr);
      std::abort();
    }
  }
  if (ws > 1) {
    channel_wait_ack_kernel<<<1, 32, 0, stream>>>(g, ctrl, timeout_ns);
  }
  if (peer_bytes > 0) {
    channel_push_all_kernel<<<ws * ctas_per_peer, 256, 0, stream>>>(
        g, ctrl, data, slot_peer_stride, local_src, local_dst, peer_bytes, ctas_per_peer);
  }
  if (ws > 1) {
    channel_publish_ready_kernel<<<1, 32, 0, stream>>>(g, ctrl);
    channel_wait_ready_kernel<<<1, 32, 0, stream>>>(g, ctrl, timeout_ns);
    if (peer_bytes > 0) {
      channel_consume_all_kernel<<<ws * ctas_per_peer, 256, 0, stream>>>(
          g, ctrl, data, slot_peer_stride, local_dst, peer_bytes, ctas_per_peer);
    }
    channel_send_ack_kernel<<<1, 32, 0, stream>>>(g, ctrl);
  }
  channel_advance_seq_kernel<<<1, 1, 0, stream>>>(g, ctrl);
}

#endif  // defined(__CUDACC__)

}  // namespace minicomm
