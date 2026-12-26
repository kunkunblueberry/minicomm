#pragma once

#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <type_traits>

#include "minicomm/resources.hpp"

namespace minicomm {

// 128B-aligned signal slot to avoid A100 L2 cache-line false sharing across peers/slots.
struct alignas(128) SignalSlot {
  std::uint64_t value;
};

static_assert(sizeof(SignalSlot) == 128, "SignalSlot must occupy one 128B L2 cache line");
static_assert(std::is_trivially_copyable_v<SignalSlot>, "SignalSlot must be trivially copyable POD");

// Non-owning POD channel handle for a directed 1-sided P2P link (local <-> one remote peer).
struct P2PChannel {
  void* local_data;
  void* remote_data;
  std::uint64_t* local_sig;
  std::uint64_t* remote_sig;
  std::size_t data_bytes;
};

static_assert(std::is_trivially_copyable_v<P2PChannel>, "P2PChannel must be trivially copyable POD");

inline P2PChannel make_p2p_channel(const PeerBufferView& data_v, const PeerBufferView& ctrl_v,
                                   int peer, std::size_t sig_slot_index = 0) noexcept {
  if (data_v.world_size < 1 || data_v.world_size > kMaxRanks ||
      ctrl_v.world_size != data_v.world_size || ctrl_v.rank != data_v.rank ||
      data_v.rank < 0 || data_v.rank >= data_v.world_size || peer < 0 ||
      peer >= data_v.world_size || sig_slot_index >= (ctrl_v.bytes / sizeof(SignalSlot)) ||
      data_v.ptrs[data_v.rank] == nullptr || data_v.ptrs[peer] == nullptr ||
      ctrl_v.ptrs[data_v.rank] == nullptr || ctrl_v.ptrs[peer] == nullptr ||
      (reinterpret_cast<std::uintptr_t>(ctrl_v.ptrs[data_v.rank]) & (alignof(SignalSlot) - 1)) != 0 ||
      (reinterpret_cast<std::uintptr_t>(ctrl_v.ptrs[peer]) & (alignof(SignalSlot) - 1)) != 0) {
    std::fprintf(stderr, "[minicomm][p2p] FATAL make_p2p_channel: invalid view, peer, or slot\n");
    std::fflush(stderr);
    std::abort();
  }
  auto* local_slots = static_cast<SignalSlot*>(ctrl_v.ptrs[data_v.rank]);
  auto* remote_slots = static_cast<SignalSlot*>(ctrl_v.ptrs[peer]);
  return P2PChannel{
      data_v.ptrs[data_v.rank],
      data_v.ptrs[peer],
      &local_slots[sig_slot_index].value,
      &remote_slots[sig_slot_index].value,
      data_v.bytes,
  };
}

#if defined(__CUDACC__)

__device__ __forceinline__ std::uint64_t globaltimer_ns() {
  std::uint64_t ns = 0;
  asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(ns));
  return ns;
}

// System-scope release store: guarantees all prior stores from this thread (or prior CTA/stream
// synchronized stores) are visible to peer GPUs before `val` becomes observable.
// Contract: single writer per directed signal slot, monotonically increasing `val >= 1`.
__device__ __forceinline__ void signal_sys(std::uint64_t* remote_sig, std::uint64_t val) {
  asm volatile("st.release.sys.global.u64 [%0], %1;" : : "l"(remote_sig), "l"(val) : "memory");
}

// System-scope acquire load: pairs with `signal_sys` so subsequent reads observe all peer stores
// sequenced before the matching release.
__device__ __forceinline__ std::uint64_t load_acquire_sys(const std::uint64_t* local_sig) {
  std::uint64_t val = 0;
  asm volatile("ld.acquire.sys.global.u64 %0, [%1];" : "=l"(val) : "l"(local_sig) : "memory");
  return val;
}

// Tight spin on a LOCAL GPU signal slot until `*local_sig >= target`.
// Polling local HBM/L2 generates zero remote NVLink read traffic.
// If `timeout_ns > 0`, checks `%globaltimer` sparsely and traps on timeout (prevents GPU hangs).
__device__ __forceinline__ void wait_sys(const std::uint64_t* local_sig, std::uint64_t target,
                                         std::uint64_t timeout_ns = 0) {
  const std::uint64_t start_ns = (timeout_ns > 0) ? globaltimer_ns() : 0;
  std::uint32_t iters = 0;
  while (load_acquire_sys(local_sig) < target) {
    if (timeout_ns > 0 && ((++iters & 0xFFFu) == 0u)) {
      if (globaltimer_ns() - start_ns >= timeout_ns) {
        __trap();
      }
    }
  }
}

// Shared cooperative copy core for non-overlapping `[dst, dst+bytes)` and `[src, src+bytes)`.
// Requires `nthreads > 0` and unique global `tid` in `[0, nthreads)`; `tid == 0` handles unaligned
// head/tail bytes.
__device__ __forceinline__ void copy_bytes_coop(void* __restrict__ dst_ptr,
                                                const void* __restrict__ src_ptr,
                                                std::size_t bytes,
                                                std::uint32_t tid,
                                                std::uint32_t nthreads) {
  if (bytes == 0) return;
  if (nthreads == 0) __trap();

  auto* dst = static_cast<std::uint8_t*>(dst_ptr);
  const auto* src = static_cast<const std::uint8_t*>(src_ptr);
  const std::uintptr_t d_addr = reinterpret_cast<std::uintptr_t>(dst);
  const std::uintptr_t s_addr = reinterpret_cast<std::uintptr_t>(src);

  if ((d_addr & 15u) == (s_addr & 15u)) {
    const std::size_t align_dist = (16u - (d_addr & 15u)) & 15u;
    const std::size_t head = (bytes < align_dist) ? bytes : align_dist;
    if (tid == 0) {
      for (std::size_t i = 0; i < head; ++i) dst[i] = src[i];
    }
    const std::size_t rem = bytes - head;
    const std::size_t vecs = rem >> 4;
    auto* __restrict__ d4 = reinterpret_cast<uint4*>(dst + head);
    const auto* __restrict__ s4 = reinterpret_cast<const uint4*>(src + head);
    const std::size_t step = static_cast<std::size_t>(nthreads);
    const std::size_t step4 = step * 4u;
    const std::size_t vecs_unroll = (vecs >= step * 3u) ? (vecs - step * 3u) : 0u;
    std::size_t i = tid;
    for (; i < vecs_unroll; i += step4) {
      const uint4 v0 = s4[i];
      const uint4 v1 = s4[i + step];
      const uint4 v2 = s4[i + step * 2u];
      const uint4 v3 = s4[i + step * 3u];
      d4[i] = v0;
      d4[i + step] = v1;
      d4[i + step * 2u] = v2;
      d4[i + step * 3u] = v3;
    }
    for (; i < vecs; i += step) {
      d4[i] = s4[i];
    }
    const std::size_t tail_off = head + (vecs << 4);
    if (tid == 0) {
      for (std::size_t i = tail_off; i < bytes; ++i) dst[i] = src[i];
    }
    return;
  }

  if ((d_addr & 3u) == (s_addr & 3u)) {
    const std::size_t align_dist = (4u - (d_addr & 3u)) & 3u;
    const std::size_t head = (bytes < align_dist) ? bytes : align_dist;
    if (tid == 0) {
      for (std::size_t i = 0; i < head; ++i) dst[i] = src[i];
    }
    const std::size_t rem = bytes - head;
    const std::size_t words = rem >> 2;
    auto* d1 = reinterpret_cast<std::uint32_t*>(dst + head);
    const auto* s1 = reinterpret_cast<const std::uint32_t*>(src + head);
    for (std::size_t i = tid; i < words; i += nthreads) {
      d1[i] = s1[i];
    }
    const std::size_t tail_off = head + (words << 2);
    if (tid == 0) {
      for (std::size_t i = tail_off; i < bytes; ++i) dst[i] = src[i];
    }
    return;
  }

  for (std::size_t i = tid; i < bytes; i += nthreads) {
    dst[i] = src[i];
  }
}

// Cooperative Push data movement primitive (local -> remote or local -> local).
__device__ __forceinline__ void put_bytes(void* __restrict__ remote_dst,
                                          const void* __restrict__ local_src,
                                          std::size_t bytes,
                                          std::uint32_t tid,
                                          std::uint32_t nthreads) {
  copy_bytes_coop(remote_dst, local_src, bytes, tid, nthreads);
}

// Cooperative Pull data movement primitive (remote -> local or local -> local).
__device__ __forceinline__ void get_bytes(void* __restrict__ local_dst,
                                          const void* __restrict__ remote_src,
                                          std::size_t bytes,
                                          std::uint32_t tid,
                                          std::uint32_t nthreads) {
  copy_bytes_coop(local_dst, remote_src, bytes, tid, nthreads);
}

// Single-CTA fused low-latency Push + system-scope release signal.
// Requires 1D single-CTA launch (`gridDim == {1,1,1}`, `blockDim.y == blockDim.z == 1`) and
// in-bounds `[src_off, src_off+bytes)` / `[dst_off, dst_off+bytes)` within `ch.data_bytes`.
// Still publishes `signal_sys(..., seq)` when `bytes == 0`.
__device__ __forceinline__ void put_with_signal(const P2PChannel& ch,
                                                std::size_t dst_off,
                                                std::size_t src_off,
                                                std::size_t bytes,
                                                std::uint64_t seq) {
  if (gridDim.x != 1 || gridDim.y != 1 || gridDim.z != 1 || blockDim.y != 1 || blockDim.z != 1) {
    __trap();
  }
  if (dst_off > ch.data_bytes || bytes > ch.data_bytes - dst_off || src_off > ch.data_bytes ||
      bytes > ch.data_bytes - src_off) {
    __trap();
  }
  auto* dst = static_cast<std::uint8_t*>(ch.remote_data) + dst_off;
  const auto* src = static_cast<const std::uint8_t*>(ch.local_data) + src_off;
  put_bytes(dst, src, bytes, threadIdx.x, blockDim.x);
  __syncthreads();
  if (threadIdx.x == 0) {
    signal_sys(ch.remote_sig, seq);
  }
}

// Single-CTA acquire wait: thread 0 acquires `target`, then `__syncthreads()` propagates
// visibility to all threads in the CTA before subsequent reads.
__device__ __forceinline__ void wait_signal_cta(const P2PChannel& ch,
                                                std::uint64_t target,
                                                std::uint64_t timeout_ns = 0) {
  if (threadIdx.x == 0) {
    wait_sys(ch.local_sig, target, timeout_ns);
  }
  __syncthreads();
}

#endif  // defined(__CUDACC__)

}  // namespace minicomm
