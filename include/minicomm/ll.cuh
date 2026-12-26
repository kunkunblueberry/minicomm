#pragma once

#include <cstddef>
#include <cstdint>
#include <type_traits>

#include "minicomm/p2p.cuh"

namespace minicomm {

// LL16 inline-flag packet (16B): carries 8B payload + two 4B flags across two naturally aligned
// scalar 64-bit halves:
//   lo = data1 (bits 0..31) | (flag1 << 32)
//   hi = data2 (bits 0..31) | (flag2 << 32)
// Each 64-bit half is written/read via scalar `st.relaxed.sys.global.u64` / `ld.relaxed.sys.global.u64`
// and unpacked from the SAME load, guaranteeing zero torn-packet acceptance on SM80 even if a 16B
// transfer splits into two 8B NVLink transactions.
struct alignas(16) LLPacket {
  std::uint64_t lo;
  std::uint64_t hi;
};

static_assert(sizeof(LLPacket) == 16, "LLPacket must be 16 bytes");
static_assert(alignof(LLPacket) == 16, "LLPacket must be 16-byte aligned");
static_assert(std::is_trivially_copyable_v<LLPacket>, "LLPacket must be trivially copyable POD");

__host__ __device__ __forceinline__ std::size_t ll_packet_count(std::size_t bytes) noexcept {
  return (bytes >> 3) + ((bytes & 7u) != 0u ? 1u : 0u);
}

__host__ __device__ __forceinline__ std::size_t ll_buffer_bytes(std::size_t payload_bytes) noexcept {
  const std::size_t pkts = ll_packet_count(payload_bytes);
  constexpr std::size_t kMaxPkts = static_cast<std::size_t>(-1) / sizeof(LLPacket);
  return (pkts > kMaxPkts) ? 0u : (pkts * sizeof(LLPacket));
}

// Monotonic 32-bit LL flag generator (never emits 0; wraps 0xFFFFFFFF -> 1).
// Callers must clear stale packets via `ll_clear_packets` before wrapping back to 1 when using
// variable-length messages.
__host__ __device__ __forceinline__ std::uint32_t ll_next_flag(std::uint32_t flag) noexcept {
  const std::uint32_t next = flag + 1u;
  return (next == 0u) ? 1u : next;
}

#if defined(__CUDACC__)

__device__ __forceinline__ std::uint64_t ll_pack_half(std::uint32_t data, std::uint32_t flag) {
  return static_cast<std::uint64_t>(data) | (static_cast<std::uint64_t>(flag) << 32);
}

// Relaxed system-scope scalar 64-bit store/load: because `data` and `flag` live in the SAME 64-bit
// word, no inter-address release/acquire fence is needed per packet (avoids per-8B L2 flushes!).
__device__ __forceinline__ void ll_write_packet(LLPacket* remote_pkt, std::uint32_t d1,
                                                std::uint32_t d2, std::uint32_t flag) {
  const std::uint64_t lo = ll_pack_half(d1, flag);
  const std::uint64_t hi = ll_pack_half(d2, flag);
  asm volatile("st.relaxed.sys.global.u64 [%0], %1;" : : "l"(&remote_pkt->lo), "l"(lo) : "memory");
  asm volatile("st.relaxed.sys.global.u64 [%0], %1;" : : "l"(&remote_pkt->hi), "l"(hi) : "memory");
}

// Non-blocking single-packet probe: returns true iff BOTH 64-bit halves carry `expected_flag`,
// unpacking `d1` and `d2` from the exact same scalar relaxed system loads.
__device__ __forceinline__ bool ll_try_read_packet(const LLPacket* local_pkt,
                                                   std::uint32_t expected_flag,
                                                   std::uint32_t* out_d1,
                                                   std::uint32_t* out_d2) {
  std::uint64_t lo = 0;
  asm volatile("ld.relaxed.sys.global.u64 %0, [%1];" : "=l"(lo) : "l"(&local_pkt->lo) : "memory");
  if (static_cast<std::uint32_t>(lo >> 32) != expected_flag) return false;
  std::uint64_t hi = 0;
  asm volatile("ld.relaxed.sys.global.u64 %0, [%1];" : "=l"(hi) : "l"(&local_pkt->hi) : "memory");
  if (static_cast<std::uint32_t>(hi >> 32) != expected_flag) return false;
  *out_d1 = static_cast<std::uint32_t>(lo & 0xFFFFFFFFu);
  *out_d2 = static_cast<std::uint32_t>(hi & 0xFFFFFFFFu);
  return true;
}

__device__ __forceinline__ void ll_clear_packets(LLPacket* buf, std::size_t num_packets,
                                                 std::uint32_t tid, std::uint32_t nthreads) {
  if (num_packets == 0) return;
  if (nthreads == 0) __trap();
  for (std::size_t p = tid; p < num_packets; p += nthreads) {
    buf[p].lo = 0ULL;
    buf[p].hi = 0ULL;
  }
}

// Cooperative LL16 sender: encodes `bytes` from `local_src` into `(bytes+7)/8` 16B packets on
// `remote_dst`. Partial tail (<8B) is zero-padded in the final packet. Requires `flag != 0`.
__device__ __forceinline__ void ll_put_packets(LLPacket* __restrict__ remote_dst,
                                               const void* __restrict__ local_src,
                                               std::size_t bytes,
                                               std::uint32_t flag,
                                               std::uint32_t tid,
                                               std::uint32_t nthreads) {
  if (bytes == 0) return;
  if (flag == 0u || nthreads == 0) __trap();

  const auto* src = static_cast<const std::uint8_t*>(local_src);
  const std::size_t num_pkts = ll_packet_count(bytes);
  const std::size_t full_pkts = bytes >> 3;
  const bool src_aligned4 = (reinterpret_cast<std::uintptr_t>(src) & 3u) == 0u;

  for (std::size_t p = tid; p < num_pkts; p += nthreads) {
    std::uint32_t d1 = 0u;
    std::uint32_t d2 = 0u;
    if (p < full_pkts && src_aligned4) {
      const auto* s32 = reinterpret_cast<const std::uint32_t*>(src + (p << 3));
      d1 = s32[0];
      d2 = s32[1];
    } else {
      const std::size_t base = p << 3;
      for (std::size_t b = 0; b < 4 && base + b < bytes; ++b) {
        d1 |= static_cast<std::uint32_t>(src[base + b]) << (b * 8u);
      }
      for (std::size_t b = 0; b < 4 && base + 4 + b < bytes; ++b) {
        d2 |= static_cast<std::uint32_t>(src[base + 4 + b]) << (b * 8u);
      }
    }
    ll_write_packet(&remote_dst[p], d1, d2, flag);
  }
}

// Cooperative LL16 receiver: spins on each packet in `local_rx` until both halves match `flag`,
// then writes exact `bytes` into `local_dst` (never clobbering bytes past `bytes`).
__device__ __forceinline__ void ll_recv_packets(void* __restrict__ local_dst,
                                                const LLPacket* __restrict__ local_rx,
                                                std::size_t bytes,
                                                std::uint32_t flag,
                                                std::uint32_t tid,
                                                std::uint32_t nthreads,
                                                std::uint64_t timeout_ns = 0) {
  if (bytes == 0) return;
  if (flag == 0u || nthreads == 0) __trap();

  auto* dst = static_cast<std::uint8_t*>(local_dst);
  const std::size_t num_pkts = ll_packet_count(bytes);
  const std::size_t full_pkts = bytes >> 3;
  const bool dst_aligned4 = (reinterpret_cast<std::uintptr_t>(dst) & 3u) == 0u;

  for (std::size_t p = tid; p < num_pkts; p += nthreads) {
    std::uint32_t d1 = 0u;
    std::uint32_t d2 = 0u;
    const std::uint64_t start_ns = (timeout_ns > 0) ? globaltimer_ns() : 0;
    std::uint32_t iters = 0;
    while (!ll_try_read_packet(&local_rx[p], flag, &d1, &d2)) {
      if (timeout_ns > 0 && ((++iters & 0xFFFu) == 0u)) {
        if (globaltimer_ns() - start_ns >= timeout_ns) __trap();
      }
    }
    if (p < full_pkts && dst_aligned4) {
      auto* d32 = reinterpret_cast<std::uint32_t*>(dst + (p << 3));
      d32[0] = d1;
      d32[1] = d2;
    } else {
      const std::size_t base = p << 3;
      for (std::size_t b = 0; b < 4 && base + b < bytes; ++b) {
        dst[base + b] = static_cast<std::uint8_t>((d1 >> (b * 8u)) & 0xFFu);
      }
      for (std::size_t b = 0; b < 4 && base + 4 + b < bytes; ++b) {
        dst[base + 4 + b] = static_cast<std::uint8_t>((d2 >> (b * 8u)) & 0xFFu);
      }
    }
  }
}

#endif  // defined(__CUDACC__)

}  // namespace minicomm
