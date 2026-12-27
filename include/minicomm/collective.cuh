#pragma once

#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>

#include "minicomm/channel.cuh"
#include "minicomm/ll.cuh"

namespace minicomm {

inline constexpr std::size_t kAllToAllLlMaxBytes = 8192;
inline constexpr std::size_t kDirectPullFusedMaxBytes = 8192;

#if defined(__CUDACC__)

__global__ inline void collective_clear_ll_kernel(LLPacket* buf, std::size_t num_pkts) {
  ll_clear_packets(buf, num_pkts, blockIdx.x * blockDim.x + threadIdx.x, gridDim.x * blockDim.x);
}

inline void validate_ll_mem(const CommGroup& g, const PeerCtrl& ctrl, const PeerMem& ll_mem,
                            std::size_t ll_slot_stride, int depth,
                            const PeerMem* staging_data) noexcept {
  const bool valid_depth = (depth == 1 || depth == 2);
  const std::size_t total_slots =
      static_cast<std::size_t>(depth) * static_cast<std::size_t>(g.world_size);
  if (!valid_group(g) || !valid_depth || ll_slot_stride < sizeof(LLPacket) ||
      (ll_slot_stride & 15u) != 0u || ll_slot_stride > ll_mem.bytes / total_slots) {
    std::fprintf(stderr, "[minicomm][collective] FATAL invalid LL buffer geometry/capacity\n");
    std::fflush(stderr);
    std::abort();
  }
  validate_peer_mem_disjoint_ctrl(g, ll_mem, ctrl, total_slots * ll_slot_stride, 15u);
  if (staging_data != nullptr) {
    for (int r = 0; r < g.world_size; ++r) {
      const std::uintptr_t l_lo = reinterpret_cast<std::uintptr_t>(ll_mem.ptrs[r]);
      const std::uintptr_t l_hi = l_lo + ll_mem.bytes;
      const std::uintptr_t d_lo = reinterpret_cast<std::uintptr_t>(staging_data->ptrs[r]);
      const std::uintptr_t d_hi = d_lo + staging_data->bytes;
      if (l_lo < d_hi && d_lo < l_hi) {
        std::fprintf(stderr, "[minicomm][collective] FATAL LL buffer overlaps staging data\n");
        std::fflush(stderr);
        std::abort();
      }
    }
  }
}

// Cold-path LL16 buffer initialization (must run before `res.freeze()`):
// Validates 16B alignment, capacity, and disjointness from `ctrl` & `staging_data`,
// deterministically zeroes local LL packets, syncs `stream`, and runs `res.barrier()`.
inline void init_ll_buffer(CommResources& res, const PeerCtrl& ctrl, const PeerMem& ll_mem,
                           std::size_t ll_slot_stride, int depth, cudaStream_t stream = nullptr,
                           const PeerMem* staging_data = nullptr) noexcept {
  const CommGroup g = res.group();
  validate_ll_mem(g, ctrl, ll_mem, ll_slot_stride, depth, staging_data);
  const std::size_t total_slots =
      static_cast<std::size_t>(depth) * static_cast<std::size_t>(g.world_size);
  const std::size_t total_pkts = (total_slots * ll_slot_stride) / sizeof(LLPacket);
  collective_clear_ll_kernel<<<16, 256, 0, stream>>>(static_cast<LLPacket*>(ll_mem.ptrs[g.rank]),
                                                     total_pkts);
  if (cudaGetLastError() != cudaSuccess || cudaStreamSynchronize(stream) != cudaSuccess) {
    std::fprintf(stderr, "[minicomm][collective] FATAL init_ll_buffer: clear failed\n");
    std::fflush(stderr);
    std::abort();
  }
  res.barrier();
}

__device__ __forceinline__ LLPacket* ll_ring_slot_ptr(const PeerMem& ll_mem, int world_size,
                                                      std::size_t ll_slot_stride, int target_rank,
                                                      int slot, int src_rank) {
  const std::size_t idx = static_cast<std::size_t>(slot) * static_cast<std::size_t>(world_size) +
                          static_cast<std::size_t>(src_rank);
  return reinterpret_cast<LLPacket*>(static_cast<std::uint8_t*>(ll_mem.ptrs[target_rank]) +
                                     idx * ll_slot_stride);
}

// Single-CTA warp-parallel LL16 AllToAll (160B params — no unused Simple staging pointers).
__global__ inline void all_to_all_ll_kernel(CommGroup g, PeerCtrl ctrl, PeerMem ll_mem,
                                            std::size_t ll_slot_stride, int depth,
                                            const void* local_src, void* local_dst,
                                            std::size_t peer_bytes, std::uint64_t timeout_ns) {
  if (gridDim.x != 1 || blockDim.x != 256 || blockDim.y != 1 || blockDim.z != 1) __trap();
  const int me = g.rank;
  const int ws = g.world_size;
  const std::uint64_t e = ctrl_current_epoch(g, ctrl);
  const int s = ctrl_slot_index(e, depth);
  const std::uint64_t d = static_cast<std::uint64_t>(depth);
  const std::uint32_t flag = static_cast<std::uint32_t>((e - 1ULL) % 0xFFFFFFFFULL) + 1u;

  if (e > d && static_cast<int>(threadIdx.x) < ws && static_cast<int>(threadIdx.x) != me) {
    wait_sys(&ctrl.ptrs[me]->ack[s][threadIdx.x].value, e - d, timeout_ns);
  }
  __syncthreads();

  const int warps_per_peer = 8 / ws;
  const int warp_id = static_cast<int>(threadIdx.x >> 5);
  const int step = warp_id / warps_per_peer;
  const std::uint32_t tid =
      static_cast<std::uint32_t>(warp_id % warps_per_peer) * 32u + (threadIdx.x & 31u);
  const std::uint32_t nthreads = static_cast<std::uint32_t>(warps_per_peer) * 32u;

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
      ll_put_packets(ll_ring_slot_ptr(ll_mem, ws, ll_slot_stride, dst, s, me), src_slice,
                     peer_bytes, flag, tid, nthreads);
    }
  }
  __syncthreads();

  const std::size_t num_pkts = ll_packet_count(peer_bytes);
  if (step < ws) {
    const int src = (me + step) % ws;
    if (src != me) {
      LLPacket* rx_pkt = ll_ring_slot_ptr(ll_mem, ws, ll_slot_stride, me, s, src);
      auto* dst_slice =
          static_cast<std::uint8_t*>(local_dst) + static_cast<std::size_t>(src) * peer_bytes;
      ll_recv_packets(dst_slice, rx_pkt, peer_bytes, flag, tid, nthreads, timeout_ns);
    }
  }
  __syncthreads();
  if (step < ws) {
    const int src = (me + step) % ws;
    if (src != me) {
      ll_clear_packets(ll_ring_slot_ptr(ll_mem, ws, ll_slot_stride, me, s, src), num_pkts, tid,
                       nthreads);
    }
  }
  __syncthreads();

  if (static_cast<int>(threadIdx.x) < ws && static_cast<int>(threadIdx.x) != me) {
    signal_sys(&ctrl.ptrs[static_cast<int>(threadIdx.x)]->ack[s][me].value, e);
  }
  if (threadIdx.x == 0) {
    ctrl.ptrs[me]->gpu_seq.value = e;
  }
}

// Size-tiered staging AllToAll router (uses LL16 for <=8KiB if `ll_mem != nullptr`, else Simple).
inline void launch_all_to_all(const CommGroup& g, const PeerCtrl& ctrl, const PeerMem& data,
                              std::size_t slot_peer_stride, int depth, const void* local_src,
                              void* local_dst, std::size_t peer_bytes, cudaStream_t stream,
                              const PeerMem* ll_mem = nullptr, std::size_t ll_slot_stride = 0,
                              std::uint64_t timeout_ns = 5000000000ULL) {
  const int ws = g.world_size;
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
  if (ll_mem != nullptr) {
    validate_ll_mem(g, ctrl, *ll_mem, ll_slot_stride, depth, &data);
  }
  if (ws == 1 || peer_bytes == 0) {
    launch_simple_exchange(g, ctrl, data, slot_peer_stride, depth, local_src, local_dst, peer_bytes,
                           stream, timeout_ns, 8);
    return;
  }
  const std::size_t need_ll = ll_buffer_bytes(peer_bytes);
  if (ll_mem != nullptr && peer_bytes <= kAllToAllLlMaxBytes && need_ll > 0 &&
      need_ll <= ll_slot_stride) {
    all_to_all_ll_kernel<<<1, 256, 0, stream>>>(g, ctrl, *ll_mem, ll_slot_stride, depth, local_src,
                                                local_dst, peer_bytes, timeout_ns);
    return;
  }
  const int ctas_per_peer = (peer_bytes >= (1u << 20)) ? 16 : 8;
  launch_simple_exchange(g, ctrl, data, slot_peer_stride, depth, local_src, local_dst, peer_bytes,
                         stream, timeout_ns, ctas_per_peer);
}

// --- Zero-Copy Direct Pull All-to-All (flat orthogonal CommGroup + PeerCtrl + PeerMem) ---

__global__ inline void direct_pull_fused_kernel(CommGroup g, PeerCtrl ctrl, PeerMem src_mem,
                                                void* __restrict__ local_dst,
                                                std::size_t peer_bytes, std::uint64_t timeout_ns) {
  if (gridDim.x != 1 || blockDim.x != 256 || blockDim.y != 1 || blockDim.z != 1) __trap();
  const int me = g.rank;
  const int ws = g.world_size;
  if (peer_bytes > src_mem.bytes / static_cast<std::size_t>(ws)) __trap();

  ChannelCtrl* local_ctrl = ctrl.ptrs[me];
  const std::uint64_t e = local_ctrl->gpu_seq.value + 1ULL;
  const int s = static_cast<int>((e - 1ULL) & 1ULL);
  const int r = static_cast<int>(threadIdx.x);

  if (ws > 1 && r < ws && r != me) {
    signal_sys(&ctrl.ptrs[r]->ready[s][me].value, e);
    wait_sys(&local_ctrl->ready[s][r].value, e, timeout_ns);
  }
  __syncthreads();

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
      const auto* src_slice = static_cast<const std::uint8_t*>(src_mem.ptrs[src]) +
                              static_cast<std::size_t>(me) * peer_bytes;
      get_bytes(dst_slice, src_slice, peer_bytes, tid, nthreads);
    }
  }
  __syncthreads();

  if (ws > 1 && r < ws && r != me) {
    signal_sys(&ctrl.ptrs[r]->ack[s][me].value, e);
    wait_sys(&local_ctrl->ack[s][r].value, e, timeout_ns);
  }
  __syncthreads();
  if (threadIdx.x == 0) {
    local_ctrl->gpu_seq.value = e;
  }
}

__global__ inline void direct_pull_ready_kernel(CommGroup g, PeerCtrl ctrl,
                                                std::uint64_t timeout_ns) {
  if (blockIdx.x != 0) return;
  const int me = g.rank;
  const int r = static_cast<int>(threadIdx.x);
  if (r >= g.world_size || r == me) return;
  ChannelCtrl* local_ctrl = ctrl.ptrs[me];
  const std::uint64_t e = local_ctrl->gpu_seq.value + 1ULL;
  const int s = static_cast<int>((e - 1ULL) & 1ULL);
  signal_sys(&ctrl.ptrs[r]->ready[s][me].value, e);
  wait_sys(&local_ctrl->ready[s][r].value, e, timeout_ns);
}

__global__ inline void direct_pull_copy_kernel(CommGroup g, PeerMem src_mem,
                                               void* __restrict__ local_dst,
                                               std::size_t peer_bytes, int ctas_per_peer) {
  const int me = g.rank;
  const int ws = g.world_size;
  if (ctas_per_peer <= 0 || peer_bytes > src_mem.bytes / static_cast<std::size_t>(ws)) __trap();
  const int step = static_cast<int>(blockIdx.x) / ctas_per_peer;
  if (step >= ws) return;
  const int src = (me + step) % ws;
  const int local_cta = static_cast<int>(blockIdx.x) % ctas_per_peer;
  const std::uint32_t tid = static_cast<std::uint32_t>(local_cta) * blockDim.x + threadIdx.x;
  const std::uint32_t nthreads = static_cast<std::uint32_t>(ctas_per_peer) * blockDim.x;
  auto* dst_slice =
      static_cast<std::uint8_t*>(local_dst) + static_cast<std::size_t>(src) * peer_bytes;
  const auto* src_slice = static_cast<const std::uint8_t*>(src_mem.ptrs[src]) +
                          static_cast<std::size_t>(me) * peer_bytes;
  get_bytes(dst_slice, src_slice, peer_bytes, tid, nthreads);
}

__global__ inline void direct_pull_ack_kernel(CommGroup g, PeerCtrl ctrl,
                                              std::uint64_t timeout_ns) {
  if (blockIdx.x != 0) return;
  const int me = g.rank;
  ChannelCtrl* local_ctrl = ctrl.ptrs[me];
  const std::uint64_t e = local_ctrl->gpu_seq.value + 1ULL;
  const int s = static_cast<int>((e - 1ULL) & 1ULL);
  const int r = static_cast<int>(threadIdx.x);
  if (g.world_size > 1 && r < g.world_size && r != me) {
    signal_sys(&ctrl.ptrs[r]->ack[s][me].value, e);
    wait_sys(&local_ctrl->ack[s][r].value, e, timeout_ns);
  }
  __syncthreads();
  if (threadIdx.x == 0) {
    local_ctrl->gpu_seq.value = e;
  }
}

// Stream-ordered, CUDA Graph-capturable zero-copy Direct Pull AllToAll.
inline void launch_all_to_all_direct(const CommGroup& g, const PeerCtrl& ctrl,
                                     const PeerMem& src_mem, void* local_dst,
                                     std::size_t peer_bytes, cudaStream_t stream,
                                     std::uint64_t timeout_ns = 5000000000ULL,
                                     int max_ctas = 96) {
  const int ws = g.world_size;
  const int me = g.rank;
  if (!valid_group(g) || max_ctas <= 0 || max_ctas > 65535 ||
      peer_bytes > src_mem.bytes / static_cast<std::size_t>(ws)) {
    std::fprintf(stderr, "[minicomm][collective] FATAL launch_all_to_all_direct: invalid args\n");
    std::fflush(stderr);
    std::abort();
  }
  validate_peer_mem_disjoint_ctrl(g, src_mem, ctrl, static_cast<std::size_t>(ws) * peer_bytes);
  if (peer_bytes > 0) {
    if (local_dst == nullptr) {
      std::fprintf(stderr, "[minicomm][collective] FATAL launch_all_to_all_direct: null dst\n");
      std::fflush(stderr);
      std::abort();
    }
    const std::size_t total_io = static_cast<std::size_t>(ws) * peer_bytes;
    const std::uintptr_t s_lo = reinterpret_cast<std::uintptr_t>(src_mem.ptrs[me]);
    const std::uintptr_t c_lo = reinterpret_cast<std::uintptr_t>(ctrl.ptrs[me]);
    const std::uintptr_t d_lo = reinterpret_cast<std::uintptr_t>(local_dst);
    const bool ovl_src = (s_lo < d_lo + total_io && d_lo < s_lo + total_io);
    const bool ovl_ctrl = (c_lo < d_lo + total_io && d_lo < c_lo + ctrl.bytes);
    if (ovl_src || ovl_ctrl) {
      std::fprintf(stderr,
                   "[minicomm][collective] FATAL launch_all_to_all_direct: dst overlaps src/ctrl\n");
      std::fflush(stderr);
      std::abort();
    }
  }

  if (peer_bytes <= kDirectPullFusedMaxBytes) {
    direct_pull_fused_kernel<<<1, 256, 0, stream>>>(g, ctrl, src_mem, local_dst, peer_bytes,
                                                    timeout_ns);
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
    direct_pull_ready_kernel<<<1, 32, 0, stream>>>(g, ctrl, timeout_ns);
  }
  direct_pull_copy_kernel<<<ws * ctas_per_peer, 256, 0, stream>>>(g, src_mem, local_dst, peer_bytes,
                                                                  ctas_per_peer);
  direct_pull_ack_kernel<<<1, 32, 0, stream>>>(g, ctrl, timeout_ns);
}

#endif  // defined(__CUDACC__)

}  // namespace minicomm
