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

// Single-CTA fused LL16 AllToAll (1 kernel launch total):
//   1) Wait ack[s][dst] >= e - depth (for e > depth).
//   2) Push LL16 packets to all dst != me (+ local self-copy if out-of-place).
//   3) Receive LL16 packets from all src != me, then immediately clear consumed LL packets
//      before returning ack[s][me] = e (prevents both stale-tail & 32-bit wrap hazards).
//   4) Thread 0 advances `gpu_seq = e`.
__global__ inline void all_to_all_ll_kernel(CollectiveChannel cc, const void* local_src,
                                            void* local_dst, std::size_t peer_bytes,
                                            std::uint64_t timeout_ns) {
  if (gridDim.x != 1 || blockDim.y != 1 || blockDim.z != 1) __trap();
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

  // 2. Push to all remote peers + local self-copy.
  for (int dst = 0; dst < ws; ++dst) {
    const auto* src_slice =
        static_cast<const std::uint8_t*>(local_src) + static_cast<std::size_t>(dst) * peer_bytes;
    if (dst == me) {
      auto* dst_slice =
          static_cast<std::uint8_t*>(local_dst) + static_cast<std::size_t>(me) * peer_bytes;
      if (dst_slice != src_slice) {
        put_bytes(dst_slice, src_slice, peer_bytes, threadIdx.x, blockDim.x);
      }
    } else {
      ll_put_packets(collective_ll_slot_ptr(cc, dst, s, me), src_slice, peer_bytes, flag,
                     threadIdx.x, blockDim.x);
    }
  }

  // 3. Receive from all remote peers and clear consumed LL packets before returning ack.
  const std::size_t num_pkts = ll_packet_count(peer_bytes);
  for (int src = 0; src < ws; ++src) {
    if (src == me) continue;
    LLPacket* rx_pkt = collective_ll_slot_ptr(cc, me, s, src);
    auto* dst_slice =
        static_cast<std::uint8_t*>(local_dst) + static_cast<std::size_t>(src) * peer_bytes;
    ll_recv_packets(dst_slice, rx_pkt, peer_bytes, flag, threadIdx.x, blockDim.x, timeout_ns);
    __syncthreads();
    ll_clear_packets(rx_pkt, num_pkts, threadIdx.x, blockDim.x);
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

#endif  // defined(__CUDACC__)

}  // namespace minicomm
