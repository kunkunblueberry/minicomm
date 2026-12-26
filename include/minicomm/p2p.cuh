#pragma once

#include <cstdint>
#include <type_traits>

namespace minicomm {

// 128B-aligned signal slot to avoid A100 L2 cache-line false sharing across peers/slots.
struct alignas(128) SignalSlot {
  std::uint64_t value;
};

static_assert(sizeof(SignalSlot) == 128, "SignalSlot must occupy one 128B L2 cache line");
static_assert(std::is_trivially_copyable_v<SignalSlot>, "SignalSlot must be trivially copyable POD");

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

#endif  // defined(__CUDACC__)

}  // namespace minicomm
