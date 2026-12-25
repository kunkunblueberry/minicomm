#pragma once

#include <cstddef>
#include <cstdint>
#include <string>
#include <type_traits>

#include "minicomm/bootstrap.hpp"

namespace minicomm {

inline constexpr int kMaxBuffers = 16;

struct PeerBufferView {
  void* ptrs[kMaxRanks];
  std::size_t bytes;
  std::size_t alloc_bytes;
  int rank;
  int world_size;
  int device_id;
};

static_assert(std::is_trivially_copyable_v<PeerBufferView>,
              "PeerBufferView must be trivially copyable POD");

struct ResourceConfig {
  int rank = 0;
  int world_size = 1;
  int device_id = 0;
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
  int alloc_buffer(std::size_t bytes);
  int register_buffer(void* local_ptr, std::size_t bytes);
  PeerBufferView buffer_view(int buf_id) const noexcept;
  void freeze();
  void barrier();
  void destroy() noexcept;

  bool is_initialized() const noexcept { return initialized_; }
  bool is_frozen() const noexcept { return frozen_; }
  int num_buffers() const noexcept { return num_buffers_; }

 private:
  enum class BufferKind : std::uint32_t {
    None = 0,
    OwnedVmm = 1,
    ExtVmm = 2,
    ExtCudaIpc = 3,
  };

  struct BufferSlot {
    BufferKind kind = BufferKind::None;
    PeerBufferView view{};
    void* peer_base[kMaxRanks]{};
    std::size_t peer_alloc_bytes[kMaxRanks]{};
    std::uint64_t handles[kMaxRanks]{};
  };

  Bootstrap bootstrap_;
  BufferSlot buffers_[kMaxBuffers]{};
  int rank_ = 0;
  int world_size_ = 0;
  int device_id_ = 0;
  std::size_t gran_ = 0;
  int num_buffers_ = 0;
  bool initialized_ = false;
  bool frozen_ = false;
};

struct WrapStats {
  std::uint64_t cuda_malloc_calls = 0;
  std::uint64_t cuda_free_calls = 0;
  std::uint64_t cu_mem_create_calls = 0;
  std::uint64_t cu_mem_map_calls = 0;
  std::uint64_t cuda_memcpy_calls = 0;
  std::uint64_t cuda_memcpy_async_d2h_calls = 0;
  std::uint64_t cuda_memset_calls = 0;
  std::uint64_t cuda_stream_sync_calls = 0;
  std::uint64_t cuda_device_sync_calls = 0;
  std::uint64_t socket_calls = 0;
  std::uint64_t pthread_create_calls = 0;
};

void freeze_runtime() noexcept;
bool is_runtime_frozen() noexcept;
void reset_runtime_freeze_for_test() noexcept;
WrapStats wrap_stats() noexcept;

}  // namespace minicomm
