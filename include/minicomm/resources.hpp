#pragma once

#include <atomic>
#include <cstddef>
#include <cstdint>
#include <string>
#include <type_traits>

#include "minicomm/bootstrap.hpp"

namespace minicomm {

struct PeerTable {
  void* data[kMaxRanks];
  void* ctrl[kMaxRanks];
  std::size_t data_bytes;
  std::size_t ctrl_bytes;
  std::size_t data_alloc_bytes;
  std::size_t ctrl_alloc_bytes;
  int rank;
  int world_size;
  int device_id;
};

static_assert(std::is_trivially_copyable_v<PeerTable>, "PeerTable must be trivially copyable POD");

struct ResourceConfig {
  int rank = 0;
  int world_size = 1;
  int device_id = 0;
  std::size_t data_bytes = 0;
  std::size_t ctrl_bytes = 0;
  std::string uds_path;
  int timeout_ms = 10000;
};

class CommResources {
 public:
  CommResources() noexcept;
  ~CommResources() noexcept;

  CommResources(const CommResources&) = delete;
  CommResources& operator=(const CommResources&) = delete;
  CommResources(CommResources&&) = delete;
  CommResources& operator=(CommResources&&) = delete;

  void init(const ResourceConfig& cfg);
  void destroy() noexcept;

  PeerTable view() const noexcept { return table_; }
  void barrier();
  bool is_initialized() const noexcept { return initialized_; }

 private:
  Bootstrap bootstrap_;
  PeerTable table_{};
  std::uint64_t data_handles_[kMaxRanks];
  std::uint64_t ctrl_handles_[kMaxRanks];
  bool initialized_ = false;
};

struct WrapStats {
  std::uint64_t cuda_malloc_calls = 0;
  std::uint64_t cuda_free_calls = 0;
  std::uint64_t cu_mem_create_calls = 0;
  std::uint64_t cu_mem_map_calls = 0;
  std::uint64_t cuda_memcpy_calls = 0;
  std::uint64_t cuda_memcpy_async_d2h_calls = 0;
  std::uint64_t cuda_stream_sync_calls = 0;
  std::uint64_t cuda_device_sync_calls = 0;
  std::uint64_t socket_calls = 0;
  std::uint64_t pthread_create_calls = 0;
};

struct RuntimeGate {
  std::atomic<bool> frozen{false};
  std::atomic<std::uint64_t> cuda_malloc_calls{0};
  std::atomic<std::uint64_t> cuda_free_calls{0};
  std::atomic<std::uint64_t> cu_mem_create_calls{0};
  std::atomic<std::uint64_t> cu_mem_map_calls{0};
  std::atomic<std::uint64_t> cuda_memcpy_calls{0};
  std::atomic<std::uint64_t> cuda_memcpy_async_d2h_calls{0};
  std::atomic<std::uint64_t> cuda_stream_sync_calls{0};
  std::atomic<std::uint64_t> cuda_device_sync_calls{0};
  std::atomic<std::uint64_t> socket_calls{0};
  std::atomic<std::uint64_t> pthread_create_calls{0};
};

extern RuntimeGate g_runtime_gate;

void freeze_runtime() noexcept;
bool is_runtime_frozen() noexcept;
void reset_runtime_freeze_for_test() noexcept;
WrapStats wrap_stats() noexcept;

}  // namespace minicomm
