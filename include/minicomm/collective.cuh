#pragma once

#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <type_traits>

#include "minicomm/channel.cuh"
#include "minicomm/ll.cuh"

namespace minicomm {

// Empirical A100 SM80 NVSwitch crossover from PR #10:
//   <= 8 KiB per peer -> single-CTA LL16 inline-flag path (1 kernel launch, 1.3-4.1 us)
//   >  8 KiB per peer -> multi-CTA Simple path (high NVLink bandwidth)
inline constexpr std::size_t kAllToAllLlMaxBytes = 8192;

// Non-owning POD collective handle combining a Simple ChannelView with an isolated LL16 buffer
// (prevents Simple raw payloads from ever spoofing LL16 inline flags).
struct CollectiveChannel {
  ChannelView simple;
  PeerBufferView ll_buf;
  std::size_t ll_slot_stride;
  bool has_ll;
};

static_assert(std::is_trivially_copyable_v<CollectiveChannel>,
              "CollectiveChannel must be trivially copyable POD");

#if defined(__CUDACC__)

__global__ inline void collective_clear_ll_kernel(LLPacket* buf, std::size_t num_pkts) {
  ll_clear_packets(buf, num_pkts, blockIdx.x * blockDim.x + threadIdx.x, gridDim.x * blockDim.x);
}

// Cold-path constructor (must be called before `res.freeze()`):
// Validates non-overlap & 16B alignment, deterministically clears this rank's entire LL buffer
// (even if externally registered with stale bytes), syncs `stream`, and runs `res.barrier()` so
// all ranks' LL slots are guaranteed zeroed before round 1 can launch.
inline CollectiveChannel make_collective_channel(CommResources& res, const ChannelView& simple_ch,
                                                 const PeerBufferView* ll_v = nullptr,
                                                 std::size_t ll_slot_stride = 0,
                                                 cudaStream_t stream = nullptr) noexcept {
  CollectiveChannel cc{};
  cc.simple = simple_ch;
  cc.has_ll = false;
  if (ll_v != nullptr) {
    const int ws = simple_ch.data.world_size;
    const std::size_t total_slots =
        static_cast<std::size_t>(simple_ch.depth) * static_cast<std::size_t>(ws);
    bool ok = (ll_v->world_size == ws && ll_v->rank == simple_ch.data.rank &&
               ll_slot_stride >= sizeof(LLPacket) && (ll_slot_stride & 15u) == 0u &&
               ll_slot_stride <= ll_v->bytes / total_slots);
    for (int r = 0; ok && r < ws; ++r) {
      if (ll_v->ptrs[r] == nullptr ||
          (reinterpret_cast<std::uintptr_t>(ll_v->ptrs[r]) & 15u) != 0u) {
        ok = false;
        break;
      }
      const std::uintptr_t l_lo = reinterpret_cast<std::uintptr_t>(ll_v->ptrs[r]);
      const std::uintptr_t l_hi = l_lo + ll_v->bytes;
      const std::uintptr_t d_lo = reinterpret_cast<std::uintptr_t>(simple_ch.data.ptrs[r]);
      const std::uintptr_t d_hi = d_lo + simple_ch.data.bytes;
      const std::uintptr_t c_lo = reinterpret_cast<std::uintptr_t>(simple_ch.ctrl.ptrs[r]);
      const std::uintptr_t c_hi = c_lo + simple_ch.ctrl.bytes;
      if ((l_lo < d_hi && d_lo < l_hi) || (l_lo < c_hi && c_lo < l_hi)) {
        ok = false;
        break;
      }
    }
    if (!ok) {
      std::fprintf(stderr, "[minicomm][collective] FATAL make_collective_channel: invalid ll_buf\n");
      std::fflush(stderr);
      std::abort();
    }
    cc.ll_buf = *ll_v;
    cc.ll_slot_stride = ll_slot_stride;
    cc.has_ll = true;

    const std::size_t total_pkts = (total_slots * ll_slot_stride) / sizeof(LLPacket);
    collective_clear_ll_kernel<<<16, 256, 0, stream>>>(
        static_cast<LLPacket*>(ll_v->ptrs[ll_v->rank]), total_pkts);
    if (cudaGetLastError() != cudaSuccess || cudaStreamSynchronize(stream) != cudaSuccess) {
      std::fprintf(stderr, "[minicomm][collective] FATAL make_collective_channel: LL clear failed\n");
      std::fflush(stderr);
      std::abort();
    }
    res.barrier();
  }
  return cc;
}

__device__ __forceinline__ LLPacket* collective_ll_slot_ptr(const CollectiveChannel& cc,
                                                            int target_rank, int slot,
                                                            int src_rank) {
  const std::size_t idx =
      static_cast<std::size_t>(slot) * static_cast<std::size_t>(cc.ll_buf.world_size) +
      static_cast<std::size_t>(src_rank);
  return reinterpret_cast<LLPacket*>(static_cast<std::uint8_t*>(cc.ll_buf.ptrs[target_rank]) +
                                     idx * cc.ll_slot_stride);
}

// Single-CTA warp-parallel LL16 AllToAll (1 kernel launch total, 256 threads = 8 warps):
//   1) Wait ack[s][dst] >= e - depth (for e > depth).
//   2) All `ws` peers push in parallel via `warps_per_peer = 8 / ws` warps with peer rotation.
//   3) All `ws - 1` remote peers receive in parallel, CTA-sync once, then clear consumed LL16
//      packets in parallel before returning ack[s][me] = e (prevents stale-tail & 32-bit wrap).
//   4) Thread 0 advances `gpu_seq = e`.
__global__ inline void all_to_all_ll_kernel(CollectiveChannel cc, const void* local_src,
                                            void* local_dst, std::size_t peer_bytes,
                                            std::uint64_t timeout_ns) {
  if (gridDim.x != 1 || blockDim.x != 256 || blockDim.y != 1 || blockDim.z != 1) __trap();
  const int me = cc.simple.data.rank;
  const int ws = cc.simple.data.world_size;
  const std::uint64_t e = channel_current_epoch(cc.simple);
  const int s = channel_slot_index(e, cc.simple.depth);
  const std::uint64_t d = static_cast<std::uint64_t>(cc.simple.depth);
  const std::uint32_t flag = static_cast<std::uint32_t>((e - 1ULL) % 0xFFFFFFFFULL) + 1u;

  // 1. Wait ack from all destinations before reusing slot `s`.
  if (e > d && static_cast<int>(threadIdx.x) < ws && static_cast<int>(threadIdx.x) != me) {
    wait_sys(&channel_ctrl_ptr(cc.simple, me)->ack[s][threadIdx.x].value, e - d, timeout_ns);
  }
  __syncthreads();

  const int warps_per_peer = 8 / ws;
  const int warp_id = static_cast<int>(threadIdx.x >> 5);
  const int step = warp_id / warps_per_peer;
  const std::uint32_t tid =
      static_cast<std::uint32_t>(warp_id % warps_per_peer) * 32u + (threadIdx.x & 31u);
  const std::uint32_t nthreads = static_cast<std::uint32_t>(warps_per_peer) * 32u;

  // 2. Push to all remote peers + local self-copy in parallel (peer-rotated).
  if (step < ws) {
    const int dst = (me + step) % ws;
    const auto* src_slice =
        static_cast<const std::uint8_t*>(local_src) + static_cast<std::size_t>(dst) * peer_bytes;
    if (dst == me) {
      auto* dst_slice =
          static_cast<std::uint8_t*>(local_dst) + static_cast<std::size_t>(me) * peer_bytes;
      if (dst_slice != src_slice) {
        put_bytes(dst_slice, src_slice, peer_bytes, tid, nthreads);
      }
    } else {
      ll_put_packets(collective_ll_slot_ptr(cc, dst, s, me), src_slice, peer_bytes, flag, tid,
                     nthreads);
    }
  }
  __syncthreads();

  // 3. Receive from all remote peers in parallel, sync once, then clear consumed LL packets.
  const std::size_t num_pkts = ll_packet_count(peer_bytes);
  if (step < ws) {
    const int src = (me + step) % ws;
    if (src != me) {
      LLPacket* rx_pkt = collective_ll_slot_ptr(cc, me, s, src);
      auto* dst_slice =
          static_cast<std::uint8_t*>(local_dst) + static_cast<std::size_t>(src) * peer_bytes;
      ll_recv_packets(dst_slice, rx_pkt, peer_bytes, flag, tid, nthreads, timeout_ns);
    }
  }
  __syncthreads();
  if (step < ws) {
    const int src = (me + step) % ws;
    if (src != me) {
      ll_clear_packets(collective_ll_slot_ptr(cc, me, s, src), num_pkts, tid, nthreads);
    }
  }
  __syncthreads();

  // 4. Return ack to all sources & advance gpu_seq on thread 0.
  if (static_cast<int>(threadIdx.x) < ws && static_cast<int>(threadIdx.x) != me) {
    signal_sys(&channel_ctrl_ptr(cc.simple, static_cast<int>(threadIdx.x))->ack[s][me].value, e);
  }
  if (threadIdx.x == 0) {
    channel_ctrl_ptr(cc.simple, me)->gpu_seq.value = e;
  }
}

// Size-tiered equal-size AllToAll router:
//   - W == 1: local self-copy (no-op if in-place) + advance gpu_seq.
//   - peer_bytes == 0: cross-rank sync via Simple path.
//   - peer_bytes <= 8 KiB and LL16 buffer available: 1-kernel fused LL16 path.
//   - peer_bytes >  8 KiB: multi-CTA Simple path (8 or 16 CTAs/peer).
inline void launch_all_to_all(const CollectiveChannel& cc, const void* local_src, void* local_dst,
                              std::size_t peer_bytes, cudaStream_t stream,
                              std::uint64_t timeout_ns = 5000000000ULL) {
  const int ws = cc.simple.data.world_size;
  if (peer_bytes > 0 && local_src != local_dst) {
    const std::size_t total_io = static_cast<std::size_t>(ws) * peer_bytes;
    const std::uintptr_t s_lo = reinterpret_cast<std::uintptr_t>(local_src);
    const std::uintptr_t d_lo = reinterpret_cast<std::uintptr_t>(local_dst);
    if (s_lo < d_lo + total_io && d_lo < s_lo + total_io) {
      std::fprintf(stderr, "[minicomm][collective] FATAL launch_all_to_all: partial overlap\n");
      std::fflush(stderr);
      std::abort();
    }
  }

  if (ws == 1 || peer_bytes == 0) {
    launch_simple_exchange(cc.simple, local_src, local_dst, peer_bytes, stream, timeout_ns, 8);
    return;
  }

  const std::size_t need_ll = ll_buffer_bytes(peer_bytes);
  if (cc.has_ll && peer_bytes <= kAllToAllLlMaxBytes && need_ll > 0 &&
      need_ll <= cc.ll_slot_stride) {
    all_to_all_ll_kernel<<<1, 256, 0, stream>>>(cc, local_src, local_dst, peer_bytes, timeout_ns);
    return;
  }

  const int ctas_per_peer = (peer_bytes >= (1u << 20)) ? 16 : 8;
  launch_simple_exchange(cc.simple, local_src, local_dst, peer_bytes, stream, timeout_ns,
                         ctas_per_peer);
}

// --- Zero-Copy Direct Pull All-to-All (no staging buffer, 1-kernel <=8KiB / 3-kernel >8KiB) ---

inline constexpr std::size_t kDirectPullFusedMaxBytes = 8192;  // 8 KiB/peer (1 CTA); >8 KiB uses multi-CTA 3-kernel

// Non-owning POD handle binding a registered source PeerBufferView and an independent 4224B
// ChannelCtrl PeerBufferView for zero-copy direct NVLink Pull AllToAll.
struct DirectAllToAllChannel {
  PeerBufferView src;
  PeerBufferView ctrl;
};

static_assert(std::is_trivially_copyable_v<DirectAllToAllChannel>,
              "DirectAllToAllChannel must be trivially copyable POD");

inline DirectAllToAllChannel make_direct_all_to_all(const PeerBufferView& src_v,
                                                    const PeerBufferView& ctrl_v) noexcept {
  const bool valid_ranks = (src_v.world_size >= 1 && src_v.world_size <= kMaxRanks &&
                            ctrl_v.world_size == src_v.world_size && ctrl_v.rank == src_v.rank &&
                            src_v.rank >= 0 && src_v.rank < src_v.world_size);
  bool ok = valid_ranks && ctrl_v.bytes >= sizeof(ChannelCtrl);
  for (int r = 0; ok && r < src_v.world_size; ++r) {
    if (src_v.ptrs[r] == nullptr || ctrl_v.ptrs[r] == nullptr ||
        (reinterpret_cast<std::uintptr_t>(ctrl_v.ptrs[r]) & (alignof(ChannelCtrl) - 1)) != 0) {
      ok = false;
      break;
    }
    const std::uintptr_t s_lo = reinterpret_cast<std::uintptr_t>(src_v.ptrs[r]);
    const std::uintptr_t s_hi = s_lo + src_v.bytes;
    const std::uintptr_t c_lo = reinterpret_cast<std::uintptr_t>(ctrl_v.ptrs[r]);
    const std::uintptr_t c_hi = c_lo + ctrl_v.bytes;
    if (s_lo < c_hi && c_lo < s_hi) {
      ok = false;
      break;
    }
  }
  if (!ok) {
    std::fprintf(stderr, "[minicomm][collective] FATAL make_direct_all_to_all: invalid views\n");
    std::fflush(stderr);
    std::abort();
  }
  return DirectAllToAllChannel{src_v, ctrl_v};
}

__global__ inline void direct_pull_fused_kernel(DirectAllToAllChannel ch, void* __restrict__ local_dst,
                                                std::size_t peer_bytes, std::uint64_t timeout_ns) {
  if (gridDim.x != 1 || blockDim.x != 256 || blockDim.y != 1 || blockDim.z != 1) __trap();
  const int me = ch.src.rank;
  const int ws = ch.src.world_size;
  if (peer_bytes > ch.src.bytes / static_cast<std::size_t>(ws)) __trap();

  auto* local_ctrl = static_cast<ChannelCtrl*>(ch.ctrl.ptrs[me]);
  const std::uint64_t e = local_ctrl->gpu_seq.value + 1ULL;
  const int s = static_cast<int>((e - 1ULL) & 1ULL);
  const int r = static_cast<int>(threadIdx.x);

  // 1. Publish ready = e (my src_v is filled) and wait for all peers' ready >= e.
  if (ws > 1 && r < ws && r != me) {
    auto* peer_ctrl = static_cast<ChannelCtrl*>(ch.ctrl.ptrs[r]);
    signal_sys(&peer_ctrl->ready[s][me].value, e);
    wait_sys(&local_ctrl->ready[s][r].value, e, timeout_ns);
  }
  __syncthreads();

  // 2. Warp-partitioned zero-copy Pull with peer rotation (8 warps across `ws` peers).
  if (peer_bytes > 0) {
    const int warps_per_peer = 8 / ws;
    const int warp_id = static_cast<int>(threadIdx.x >> 5);
    const int step = warp_id / warps_per_peer;
    if (step < ws) {
      const int src = (me + step) % ws;
      const std::uint32_t tid =
          static_cast<std::uint32_t>(warp_id % warps_per_peer) * 32u + (threadIdx.x & 31u);
      const std::uint32_t nthreads = static_cast<std::uint32_t>(warps_per_peer) * 32u;
      auto* dst_slice =
          static_cast<std::uint8_t*>(local_dst) + static_cast<std::size_t>(src) * peer_bytes;
      const auto* src_slice = static_cast<const std::uint8_t*>(ch.src.ptrs[src]) +
                              static_cast<std::size_t>(me) * peer_bytes;
      get_bytes(dst_slice, src_slice, peer_bytes, tid, nthreads);
    }
  }
  __syncthreads();

  // 3. Publish ack = e (done reading peers' src_v), wait all acks, then advance gpu_seq.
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

__global__ inline void direct_pull_ready_kernel(DirectAllToAllChannel ch,
                                                std::uint64_t timeout_ns) {
  if (blockIdx.x != 0) return;
  const int me = ch.src.rank;
  const int ws = ch.src.world_size;
  const int r = static_cast<int>(threadIdx.x);
  if (r >= ws || r == me) return;
  auto* local_ctrl = static_cast<ChannelCtrl*>(ch.ctrl.ptrs[me]);
  auto* peer_ctrl = static_cast<ChannelCtrl*>(ch.ctrl.ptrs[r]);
  const std::uint64_t e = local_ctrl->gpu_seq.value + 1ULL;
  const int s = static_cast<int>((e - 1ULL) & 1ULL);
  signal_sys(&peer_ctrl->ready[s][me].value, e);
  wait_sys(&local_ctrl->ready[s][r].value, e, timeout_ns);
}

__global__ inline void direct_pull_copy_kernel(DirectAllToAllChannel ch, void* __restrict__ local_dst,
                                               std::size_t peer_bytes, int ctas_per_peer) {
  const int me = ch.src.rank;
  const int ws = ch.src.world_size;
  if (ctas_per_peer <= 0 || peer_bytes > ch.src.bytes / static_cast<std::size_t>(ws)) __trap();
  const int step = static_cast<int>(blockIdx.x) / ctas_per_peer;
  if (step >= ws) return;
  const int src = (me + step) % ws;
  const int local_cta = static_cast<int>(blockIdx.x) % ctas_per_peer;
  const std::uint32_t tid = static_cast<std::uint32_t>(local_cta) * blockDim.x + threadIdx.x;
  const std::uint32_t nthreads = static_cast<std::uint32_t>(ctas_per_peer) * blockDim.x;
  auto* dst_slice =
      static_cast<std::uint8_t*>(local_dst) + static_cast<std::size_t>(src) * peer_bytes;
  const auto* src_slice = static_cast<const std::uint8_t*>(ch.src.ptrs[src]) +
                          static_cast<std::size_t>(me) * peer_bytes;
  get_bytes(dst_slice, src_slice, peer_bytes, tid, nthreads);
}

__global__ inline void direct_pull_ack_kernel(DirectAllToAllChannel ch, std::uint64_t timeout_ns) {
  if (blockIdx.x != 0) return;
  const int me = ch.src.rank;
  const int ws = ch.src.world_size;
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

// Stream-ordered, CUDA Graph-capturable zero-copy Direct Pull AllToAll.
// Requires `local_dst` disjoint from `ch.src.ptrs[me]` and `ch.ctrl.ptrs[me]`.
// `max_ctas` caps total grid CTAs across all `ws` peers (default 96; e.g. 24 for GEMM overlap).
inline void launch_all_to_all_direct(const DirectAllToAllChannel& ch, void* local_dst,
                                     std::size_t peer_bytes, cudaStream_t stream,
                                     std::uint64_t timeout_ns = 5000000000ULL,
                                     int max_ctas = 96) {
  const int ws = ch.src.world_size;
  const int me = ch.src.rank;
  if (max_ctas <= 0 || max_ctas > 65535 ||
      peer_bytes > ch.src.bytes / static_cast<std::size_t>(ws)) {
    std::fprintf(stderr, "[minicomm][collective] FATAL launch_all_to_all_direct: invalid args\n");
    std::fflush(stderr);
    std::abort();
  }
  if (peer_bytes > 0) {
    if (local_dst == nullptr) {
      std::fprintf(stderr, "[minicomm][collective] FATAL launch_all_to_all_direct: null dst\n");
      std::fflush(stderr);
      std::abort();
    }
    const std::size_t total_io = static_cast<std::size_t>(ws) * peer_bytes;
    const std::uintptr_t s_lo = reinterpret_cast<std::uintptr_t>(ch.src.ptrs[me]);
    const std::uintptr_t c_lo = reinterpret_cast<std::uintptr_t>(ch.ctrl.ptrs[me]);
    const std::uintptr_t d_lo = reinterpret_cast<std::uintptr_t>(local_dst);
    const bool ovl_src = (s_lo < d_lo + total_io && d_lo < s_lo + total_io);
    const bool ovl_ctrl = (c_lo < d_lo + total_io && d_lo < c_lo + ch.ctrl.bytes);
    if (ovl_src || ovl_ctrl) {
      std::fprintf(stderr,
                   "[minicomm][collective] FATAL launch_all_to_all_direct: dst overlaps src/ctrl\n");
      std::fflush(stderr);
      std::abort();
    }
  }

  if (peer_bytes <= kDirectPullFusedMaxBytes) {
    direct_pull_fused_kernel<<<1, 256, 0, stream>>>(ch, local_dst, peer_bytes, timeout_ns);
    return;
  }
  if (max_ctas < ws) {
    std::fprintf(stderr, "[minicomm][collective] FATAL launch_all_to_all_direct: max_ctas < W\n");
    std::fflush(stderr);
    std::abort();
  }

  const int budget = (peer_bytes >= (1u << 20)) ? max_ctas : ((max_ctas < 32) ? max_ctas : 32);
  const int ctas_per_peer = budget / ws;
  if (ws > 1) {
    direct_pull_ready_kernel<<<1, 32, 0, stream>>>(ch, timeout_ns);
  }
  direct_pull_copy_kernel<<<ws * ctas_per_peer, 256, 0, stream>>>(ch, local_dst, peer_bytes,
                                                                  ctas_per_peer);
  direct_pull_ack_kernel<<<1, 32, 0, stream>>>(ch, timeout_ns);
}

#endif  // defined(__CUDACC__)

}  // namespace minicomm
