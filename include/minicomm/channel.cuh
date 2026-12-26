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
// Layout:
//   - gpu_seq: monotonically incremented by a single writer after all readers in a round finish.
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

// Non-owning POD view binding a data PeerBufferView and a ChannelCtrl PeerBufferView.
// Disjoint payload layout per (slot, src_rank):
//   offset(slot, src) = (slot * world_size + src) * slot_peer_stride.
struct ChannelView {
  PeerBufferView data;
  PeerBufferView ctrl;
  std::size_t slot_peer_stride;
  int depth;
};

static_assert(std::is_trivially_copyable_v<ChannelView>,
              "ChannelView must be trivially copyable POD");

inline ChannelView make_channel_view(const PeerBufferView& data_v, const PeerBufferView& ctrl_v,
                                     std::size_t slot_peer_stride, int depth = 2) noexcept {
  const bool valid_depth = (depth == 1 || depth == 2);
  const bool valid_ranks = (data_v.world_size >= 1 && data_v.world_size <= kMaxRanks &&
                            ctrl_v.world_size == data_v.world_size &&
                            ctrl_v.rank == data_v.rank && data_v.rank >= 0 &&
                            data_v.rank < data_v.world_size);
  bool ptrs_ok =
      valid_depth && valid_ranks && slot_peer_stride > 0 && ctrl_v.bytes >= sizeof(ChannelCtrl);
  if (ptrs_ok) {
    const std::size_t total_slots =
        static_cast<std::size_t>(depth) * static_cast<std::size_t>(data_v.world_size);
    if (slot_peer_stride > data_v.bytes / total_slots) ptrs_ok = false;
  }
  if (ptrs_ok) {
    for (int r = 0; r < data_v.world_size; ++r) {
      if (data_v.ptrs[r] == nullptr || ctrl_v.ptrs[r] == nullptr ||
          (reinterpret_cast<std::uintptr_t>(ctrl_v.ptrs[r]) & (alignof(ChannelCtrl) - 1)) != 0) {
        ptrs_ok = false;
        break;
      }
      const std::uintptr_t d_lo = reinterpret_cast<std::uintptr_t>(data_v.ptrs[r]);
      const std::uintptr_t d_hi = d_lo + data_v.bytes;
      const std::uintptr_t c_lo = reinterpret_cast<std::uintptr_t>(ctrl_v.ptrs[r]);
      const std::uintptr_t c_hi = c_lo + ctrl_v.bytes;
      if (d_lo < c_hi && c_lo < d_hi) {
        ptrs_ok = false;
        break;
      }
    }
  }
  if (!ptrs_ok) {
    std::fprintf(stderr, "[minicomm][channel] FATAL make_channel_view: invalid view/depth/overlap\n");
    std::fflush(stderr);
    std::abort();
  }
  return ChannelView{data_v, ctrl_v, slot_peer_stride, depth};
}

#if defined(__CUDACC__)

__device__ __forceinline__ ChannelCtrl* channel_ctrl_ptr(const ChannelView& ch, int rank) {
  return static_cast<ChannelCtrl*>(ch.ctrl.ptrs[rank]);
}

__device__ __forceinline__ std::uint64_t channel_current_epoch(const ChannelView& ch) {
  return channel_ctrl_ptr(ch, ch.ctrl.rank)->gpu_seq.value + 1ULL;
}

__device__ __forceinline__ int channel_slot_index(std::uint64_t epoch, int depth) {
  return static_cast<int>((epoch - 1ULL) % static_cast<std::uint64_t>(depth));
}

__device__ __forceinline__ std::uint8_t* channel_slot_ptr(const ChannelView& ch, int target_rank,
                                                          int slot, int src_rank) {
  const std::size_t idx =
      static_cast<std::size_t>(slot) * static_cast<std::size_t>(ch.data.world_size) +
      static_cast<std::size_t>(src_rank);
  return static_cast<std::uint8_t*>(ch.data.ptrs[target_rank]) + idx * ch.slot_peer_stride;
}

// Phase 1: Before writing slot `s` for epoch `e`, wait until every peer `dst` has acked `e - depth`.
__global__ inline void channel_wait_ack_kernel(ChannelView ch, std::uint64_t timeout_ns) {
  const int r = static_cast<int>(threadIdx.x);
  if (blockIdx.x != 0 || r >= ch.ctrl.world_size || r == ch.ctrl.rank) return;
  const std::uint64_t e = channel_current_epoch(ch);
  const std::uint64_t d = static_cast<std::uint64_t>(ch.depth);
  if (e <= d) return;
  const int s = channel_slot_index(e, ch.depth);
  wait_sys(&channel_ctrl_ptr(ch, ch.ctrl.rank)->ack[s][r].value, e - d, timeout_ns);
}

// Phase 2: After prior stream kernels finish pushing payload into slot `s`, publish ready = e.
__global__ inline void channel_publish_ready_kernel(ChannelView ch) {
  const int dst = static_cast<int>(threadIdx.x);
  if (blockIdx.x != 0 || dst >= ch.ctrl.world_size || dst == ch.ctrl.rank) return;
  const std::uint64_t e = channel_current_epoch(ch);
  const int s = channel_slot_index(e, ch.depth);
  signal_sys(&channel_ctrl_ptr(ch, dst)->ready[s][ch.ctrl.rank].value, e);
}

// Phase 3: Wait until every peer `src` has published ready >= e for slot `s`.
__global__ inline void channel_wait_ready_kernel(ChannelView ch, std::uint64_t timeout_ns) {
  const int src = static_cast<int>(threadIdx.x);
  if (blockIdx.x != 0 || src >= ch.ctrl.world_size || src == ch.ctrl.rank) return;
  const std::uint64_t e = channel_current_epoch(ch);
  const int s = channel_slot_index(e, ch.depth);
  wait_sys(&channel_ctrl_ptr(ch, ch.ctrl.rank)->ready[s][src].value, e, timeout_ns);
}

// Phase 4: After all local consumers finish reading slot `s`, return ack = e to every peer `src`.
__global__ inline void channel_send_ack_kernel(ChannelView ch) {
  const int src = static_cast<int>(threadIdx.x);
  if (blockIdx.x != 0 || src >= ch.ctrl.world_size || src == ch.ctrl.rank) return;
  const std::uint64_t e = channel_current_epoch(ch);
  const int s = channel_slot_index(e, ch.depth);
  signal_sys(&channel_ctrl_ptr(ch, src)->ack[s][ch.ctrl.rank].value, e);
}

// Phase 5: Single writer advances `gpu_seq` after all phase readers on this stream have completed.
__global__ inline void channel_advance_seq_kernel(ChannelView ch) {
  if (blockIdx.x != 0 || threadIdx.x != 0) return;
  ChannelCtrl* local = channel_ctrl_ptr(ch, ch.ctrl.rank);
  local->gpu_seq.value = local->gpu_seq.value + 1ULL;
}

// Multi-CTA Push for all peers (including local self-copy to `local_dst + me * peer_bytes`).
// Grid is partitioned into `world_size` groups of `ctas_per_peer` CTAs so each peer gets an
// independent `[0, ctas_per_peer * blockDim.x)` thread index range.
__global__ inline void channel_push_all_kernel(ChannelView ch, const void* local_src,
                                               void* local_dst, std::size_t peer_bytes,
                                               int ctas_per_peer) {
  if (peer_bytes > ch.slot_peer_stride || ctas_per_peer <= 0) __trap();
  const int dst = static_cast<int>(blockIdx.x) / ctas_per_peer;
  if (dst >= ch.data.world_size) return;
  const int local_cta = static_cast<int>(blockIdx.x) % ctas_per_peer;
  const std::uint32_t tid = static_cast<std::uint32_t>(local_cta) * blockDim.x + threadIdx.x;
  const std::uint32_t nthreads = static_cast<std::uint32_t>(ctas_per_peer) * blockDim.x;

  const int me = ch.data.rank;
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
  const std::uint64_t e = channel_current_epoch(ch);
  const int s = channel_slot_index(e, ch.depth);
  put_bytes(channel_slot_ptr(ch, dst, s, me), src_slice, peer_bytes, tid, nthreads);
}

// Multi-CTA local consume from remote peers' incoming slots into `local_dst + src * peer_bytes`.
__global__ inline void channel_consume_all_kernel(ChannelView ch, void* local_dst,
                                                  std::size_t peer_bytes, int ctas_per_peer) {
  if (peer_bytes > ch.slot_peer_stride || ctas_per_peer <= 0) __trap();
  const int src = static_cast<int>(blockIdx.x) / ctas_per_peer;
  if (src >= ch.data.world_size || src == ch.data.rank) return;
  const int local_cta = static_cast<int>(blockIdx.x) % ctas_per_peer;
  const std::uint32_t tid = static_cast<std::uint32_t>(local_cta) * blockDim.x + threadIdx.x;
  const std::uint32_t nthreads = static_cast<std::uint32_t>(ctas_per_peer) * blockDim.x;

  const int me = ch.data.rank;
  const std::uint64_t e = channel_current_epoch(ch);
  const int s = channel_slot_index(e, ch.depth);
  auto* dst_slice =
      static_cast<std::uint8_t*>(local_dst) + static_cast<std::size_t>(src) * peer_bytes;
  put_bytes(dst_slice, channel_slot_ptr(ch, me, s, src), peer_bytes, tid, nthreads);
}

// Stream-ordered, CUDA Graph-capturable Simple all-to-all exchange using GPU-resident `gpu_seq`.
// Supports `peer_bytes == 0` (still performs full cross-rank synchronization) and `world_size == 1`.
inline void launch_simple_exchange(const ChannelView& ch, const void* local_src, void* local_dst,
                                   std::size_t peer_bytes, cudaStream_t stream,
                                   std::uint64_t timeout_ns = 5000000000ULL,
                                   int ctas_per_peer = 8) {
  if (peer_bytes > ch.slot_peer_stride || ctas_per_peer <= 0 || ctas_per_peer > 65535) {
    std::fprintf(stderr, "[minicomm][channel] FATAL launch_simple_exchange: invalid args\n");
    std::fflush(stderr);
    std::abort();
  }
  const int ws = ch.data.world_size;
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
    channel_wait_ack_kernel<<<1, 32, 0, stream>>>(ch, timeout_ns);
  }
  if (peer_bytes > 0) {
    channel_push_all_kernel<<<ws * ctas_per_peer, 256, 0, stream>>>(ch, local_src, local_dst,
                                                                    peer_bytes, ctas_per_peer);
  }
  if (ws > 1) {
    channel_publish_ready_kernel<<<1, 32, 0, stream>>>(ch);
    channel_wait_ready_kernel<<<1, 32, 0, stream>>>(ch, timeout_ns);
    if (peer_bytes > 0) {
      channel_consume_all_kernel<<<ws * ctas_per_peer, 256, 0, stream>>>(ch, local_dst, peer_bytes,
                                                                         ctas_per_peer);
    }
    channel_send_ack_kernel<<<1, 32, 0, stream>>>(ch);
  }
  channel_advance_seq_kernel<<<1, 1, 0, stream>>>(ch);
}

#endif  // defined(__CUDACC__)

}  // namespace minicomm
