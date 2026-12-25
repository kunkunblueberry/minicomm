#include "minicomm/resources.hpp"

#include <cuda.h>
#include <cuda_runtime.h>
#include <unistd.h>

#include <atomic>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <type_traits>

namespace minicomm {

static_assert(sizeof(CUdeviceptr) == sizeof(std::uint64_t), "CUdeviceptr must be 64-bit");
static_assert(sizeof(CUmemGenericAllocationHandle) == sizeof(std::uint64_t),
              "CUmemGenericAllocationHandle must be 64-bit");

struct RuntimeGate {
  std::atomic<bool> frozen{false};
  std::atomic<std::uint64_t> cuda_malloc_calls{0};
  std::atomic<std::uint64_t> cuda_free_calls{0};
  std::atomic<std::uint64_t> cu_mem_create_calls{0};
  std::atomic<std::uint64_t> cu_mem_map_calls{0};
  std::atomic<std::uint64_t> cuda_memcpy_calls{0};
  std::atomic<std::uint64_t> cuda_memcpy_async_d2h_calls{0};
  std::atomic<std::uint64_t> cuda_memset_calls{0};
  std::atomic<std::uint64_t> cuda_stream_sync_calls{0};
  std::atomic<std::uint64_t> cuda_device_sync_calls{0};
  std::atomic<std::uint64_t> socket_calls{0};
  std::atomic<std::uint64_t> pthread_create_calls{0};
};

static RuntimeGate g_runtime_gate{};

extern "C" void minicomm_on_wrapped_call(int kind, const char* fn_name) noexcept {
  switch (kind) {
    case 0: g_runtime_gate.cuda_malloc_calls.fetch_add(1, std::memory_order_relaxed); break;
    case 1: g_runtime_gate.cuda_free_calls.fetch_add(1, std::memory_order_relaxed); break;
    case 2: g_runtime_gate.cu_mem_create_calls.fetch_add(1, std::memory_order_relaxed); break;
    case 3: g_runtime_gate.cu_mem_map_calls.fetch_add(1, std::memory_order_relaxed); break;
    case 4: g_runtime_gate.cuda_memcpy_calls.fetch_add(1, std::memory_order_relaxed); break;
    case 5: g_runtime_gate.cuda_memcpy_async_d2h_calls.fetch_add(1, std::memory_order_relaxed); break;
    case 6: g_runtime_gate.cuda_memset_calls.fetch_add(1, std::memory_order_relaxed); break;
    case 7: g_runtime_gate.cuda_stream_sync_calls.fetch_add(1, std::memory_order_relaxed); break;
    case 8: g_runtime_gate.cuda_device_sync_calls.fetch_add(1, std::memory_order_relaxed); break;
    case 9: g_runtime_gate.socket_calls.fetch_add(1, std::memory_order_relaxed); break;
    case 10: g_runtime_gate.pthread_create_calls.fetch_add(1, std::memory_order_relaxed); break;
    default: break;
  }
  if (g_runtime_gate.frozen.load(std::memory_order_acquire)) {
    std::fprintf(stderr, "[minicomm][iron-cage] FATAL: %s called after freeze_runtime()\n",
                 fn_name);
    std::fflush(stderr);
    std::abort();
  }
}

void freeze_runtime() noexcept {
  g_runtime_gate.frozen.store(true, std::memory_order_release);
}

bool is_runtime_frozen() noexcept {
  return g_runtime_gate.frozen.load(std::memory_order_acquire);
}

void reset_runtime_freeze_for_test() noexcept {
  g_runtime_gate.frozen.store(false, std::memory_order_release);
}

WrapStats wrap_stats() noexcept {
  WrapStats s{};
  s.cuda_malloc_calls = g_runtime_gate.cuda_malloc_calls.load(std::memory_order_relaxed);
  s.cuda_free_calls = g_runtime_gate.cuda_free_calls.load(std::memory_order_relaxed);
  s.cu_mem_create_calls = g_runtime_gate.cu_mem_create_calls.load(std::memory_order_relaxed);
  s.cu_mem_map_calls = g_runtime_gate.cu_mem_map_calls.load(std::memory_order_relaxed);
  s.cuda_memcpy_calls = g_runtime_gate.cuda_memcpy_calls.load(std::memory_order_relaxed);
  s.cuda_memcpy_async_d2h_calls =
      g_runtime_gate.cuda_memcpy_async_d2h_calls.load(std::memory_order_relaxed);
  s.cuda_memset_calls = g_runtime_gate.cuda_memset_calls.load(std::memory_order_relaxed);
  s.cuda_stream_sync_calls = g_runtime_gate.cuda_stream_sync_calls.load(std::memory_order_relaxed);
  s.cuda_device_sync_calls = g_runtime_gate.cuda_device_sync_calls.load(std::memory_order_relaxed);
  s.socket_calls = g_runtime_gate.socket_calls.load(std::memory_order_relaxed);
  s.pthread_create_calls = g_runtime_gate.pthread_create_calls.load(std::memory_order_relaxed);
  return s;
}

namespace {

constexpr std::uint32_t kPeerMetaMagic = 0x4D43564Du;  // "MCVM"
constexpr std::uint32_t kPeerMetaLayoutVersion = 1u;

struct PeerMeta {
  std::uint32_t magic;
  std::uint32_t layout_version;
  int rank;
  int world_size;
  int device_id;
  cudaUUID_t gpu_uuid;
  std::size_t data_bytes;
  std::size_t ctrl_bytes;
  std::size_t data_alloc_bytes;
  std::size_t ctrl_alloc_bytes;
};

static_assert(std::is_trivially_copyable_v<PeerMeta>, "PeerMeta must be POD");

[[noreturn]] void fail_loud(const char* op, const char* msg) {
  std::fprintf(stderr, "[minicomm][resources] FATAL %s: %s\n", op, msg);
  std::fflush(stderr);
  std::abort();
}

void check_cuda(cudaError_t err, const char* op) {
  if (err != cudaSuccess) {
    std::fprintf(stderr, "[minicomm][resources] FATAL %s: %s (%d)\n",
                 op, cudaGetErrorString(err), static_cast<int>(err));
    std::fflush(stderr);
    std::abort();
  }
}

void check_cu(CUresult err, const char* op) {
  if (err != CUDA_SUCCESS) {
    const char* name = "unknown";
    const char* desc = "unknown";
    cuGetErrorName(err, &name);
    cuGetErrorString(err, &desc);
    std::fprintf(stderr, "[minicomm][resources] FATAL %s: %s (%s)\n", op, name, desc);
    std::fflush(stderr);
    std::abort();
  }
}

std::size_t align_up(std::size_t bytes, std::size_t gran) {
  if (gran == 0) fail_loud("align_up", "granularity is 0");
  if (bytes > std::numeric_limits<std::size_t>::max() - (gran - 1)) {
    fail_loud("align_up", "size overflow");
  }
  return ((bytes + gran - 1) / gran) * gran;
}

void alloc_and_map_local(std::size_t alloc_bytes, std::size_t gran,
                         const CUmemAllocationProp& prop, int device_id,
                         std::uint64_t* out_handle, std::uint64_t* out_va) {
  CUmemGenericAllocationHandle handle = 0;
  CUdeviceptr va = 0;
  check_cu(cuMemCreate(&handle, alloc_bytes, &prop, 0), "cuMemCreate");
  check_cu(cuMemAddressReserve(&va, alloc_bytes, gran, 0, 0), "cuMemAddressReserve");
  check_cu(cuMemMap(va, alloc_bytes, 0, handle, 0), "cuMemMap");

  CUmemAccessDesc access{};
  access.location.type = CU_MEM_LOCATION_TYPE_DEVICE;
  access.location.id = device_id;
  access.flags = CU_MEM_ACCESS_FLAGS_PROT_READWRITE;
  check_cu(cuMemSetAccess(va, alloc_bytes, &access, 1), "cuMemSetAccess(local)");

  check_cuda(cudaMemset(reinterpret_cast<void*>(va), 0, alloc_bytes), "cudaMemset");

  *out_handle = static_cast<std::uint64_t>(handle);
  *out_va = static_cast<std::uint64_t>(va);
}

void import_and_map_remote(int fd, std::size_t alloc_bytes, std::size_t gran, int my_device_id,
                           std::uint64_t* out_handle, std::uint64_t* out_va) {
  CUmemGenericAllocationHandle handle = 0;
  const CUresult rc = cuMemImportFromShareableHandle(
      &handle, reinterpret_cast<void*>(static_cast<std::uintptr_t>(fd)),
      CU_MEM_HANDLE_TYPE_POSIX_FILE_DESCRIPTOR);
  ::close(fd);
  check_cu(rc, "cuMemImportFromShareableHandle");

  CUdeviceptr va = 0;
  check_cu(cuMemAddressReserve(&va, alloc_bytes, gran, 0, 0), "cuMemAddressReserve(remote)");
  check_cu(cuMemMap(va, alloc_bytes, 0, handle, 0), "cuMemMap(remote)");

  CUmemAccessDesc access{};
  access.location.type = CU_MEM_LOCATION_TYPE_DEVICE;
  access.location.id = my_device_id;
  access.flags = CU_MEM_ACCESS_FLAGS_PROT_READWRITE;
  check_cu(cuMemSetAccess(va, alloc_bytes, &access, 1), "cuMemSetAccess(remote)");

  *out_handle = static_cast<std::uint64_t>(handle);
  *out_va = static_cast<std::uint64_t>(va);
}

void release_mapping(std::uint64_t& va, std::uint64_t& handle, std::size_t alloc_bytes) noexcept {
  if (va != 0) {
    (void)cuMemUnmap(static_cast<CUdeviceptr>(va), alloc_bytes);
    (void)cuMemAddressFree(static_cast<CUdeviceptr>(va), alloc_bytes);
    va = 0;
  }
  if (handle != 0) {
    (void)cuMemRelease(static_cast<CUmemGenericAllocationHandle>(handle));
    handle = 0;
  }
}

int find_device_by_uuid(const cudaUUID_t& target_uuid, int dev_count) {
  for (int d = 0; d < dev_count; ++d) {
    cudaDeviceProp p{};
    check_cuda(cudaGetDeviceProperties(&p, d), "cudaGetDeviceProperties(peer)");
    if (std::memcmp(&p.uuid, &target_uuid, sizeof(cudaUUID_t)) == 0) {
      return d;
    }
  }
  return -1;
}

}  // namespace

CommResources::CommResources() noexcept {
  for (int i = 0; i < kMaxRanks; ++i) {
    data_handles_[i] = 0;
    ctrl_handles_[i] = 0;
  }
}

CommResources::~CommResources() noexcept { destroy(); }

void CommResources::barrier() {
  if (!initialized_) fail_loud("barrier", "CommResources is not initialized");
  if (is_runtime_frozen()) {
    fail_loud("barrier", "CommResources::barrier() called after freeze_runtime()");
  }
  bootstrap_.barrier();
}

void CommResources::init(const ResourceConfig& cfg) {
  if (initialized_) fail_loud("init", "CommResources already initialized");
  if (cfg.world_size < 1 || cfg.world_size > kMaxRanks) {
    fail_loud("init", "world_size must be in [1, 8]");
  }
  if (cfg.rank < 0 || cfg.rank >= cfg.world_size) {
    fail_loud("init", "rank out of [0, world_size)");
  }
  if (cfg.device_id < 0) fail_loud("init", "device_id must be >= 0");
  if (cfg.data_bytes == 0 || cfg.ctrl_bytes == 0) {
    fail_loud("init", "data_bytes and ctrl_bytes must be > 0");
  }

  int dev_count = 0;
  check_cuda(cudaGetDeviceCount(&dev_count), "cudaGetDeviceCount");
  if (cfg.device_id >= dev_count) fail_loud("init", "device_id >= visible GPU count");

  check_cuda(cudaSetDevice(cfg.device_id), "cudaSetDevice");
  check_cuda(cudaFree(nullptr), "cudaFree(0)");
  check_cu(cuInit(0), "cuInit");

  CUdevice cu_dev = 0;
  check_cu(cuDeviceGet(&cu_dev, cfg.device_id), "cuDeviceGet");

  int vmm_supported = 0;
  int posix_fd_supported = 0;
  check_cu(cuDeviceGetAttribute(&vmm_supported,
                                CU_DEVICE_ATTRIBUTE_VIRTUAL_MEMORY_MANAGEMENT_SUPPORTED, cu_dev),
           "cuDeviceGetAttribute(VMM)");
  check_cu(cuDeviceGetAttribute(&posix_fd_supported,
                                CU_DEVICE_ATTRIBUTE_HANDLE_TYPE_POSIX_FILE_DESCRIPTOR_SUPPORTED,
                                cu_dev),
           "cuDeviceGetAttribute(POSIX_FD)");
  if (!vmm_supported || !posix_fd_supported) {
    fail_loud("init", "GPU does not support CUDA VMM or POSIX FD shareable handles");
  }

  CUmemAllocationProp prop{};
  prop.type = CU_MEM_ALLOCATION_TYPE_PINNED;
  prop.location.type = CU_MEM_LOCATION_TYPE_DEVICE;
  prop.location.id = cfg.device_id;
  prop.requestedHandleTypes = CU_MEM_HANDLE_TYPE_POSIX_FILE_DESCRIPTOR;

  // Initialize bootstrap BEFORE any local VMM allocation so bad_alloc/handshake errors never leak GPU memory.
  bootstrap_.init(cfg.rank, cfg.world_size, cfg.uds_path, cfg.timeout_ms);

  std::size_t gran = 0;
  check_cu(cuMemGetAllocationGranularity(&gran, &prop, CU_MEM_ALLOC_GRANULARITY_MINIMUM),
           "cuMemGetAllocationGranularity");

  const std::size_t data_alloc_bytes = align_up(cfg.data_bytes, gran);
  const std::size_t ctrl_alloc_bytes = align_up(cfg.ctrl_bytes, gran);

  cudaDeviceProp dev_prop{};
  check_cuda(cudaGetDeviceProperties(&dev_prop, cfg.device_id), "cudaGetDeviceProperties");

  PeerMeta my_meta{};
  my_meta.magic = kPeerMetaMagic;
  my_meta.layout_version = kPeerMetaLayoutVersion;
  my_meta.rank = cfg.rank;
  my_meta.world_size = cfg.world_size;
  my_meta.device_id = cfg.device_id;
  my_meta.gpu_uuid = dev_prop.uuid;
  my_meta.data_bytes = cfg.data_bytes;
  my_meta.ctrl_bytes = cfg.ctrl_bytes;
  my_meta.data_alloc_bytes = data_alloc_bytes;
  my_meta.ctrl_alloc_bytes = ctrl_alloc_bytes;

  // Exchange & validate ALL metadata, unique UUIDs, and bidirectional P2P BEFORE allocating/exporting FDs!
  PeerMeta all_meta[kMaxRanks]{};
  bootstrap_.allgather(&my_meta, all_meta, sizeof(PeerMeta));

  for (int r = 0; r < cfg.world_size; ++r) {
    const PeerMeta& m = all_meta[r];
    if (m.magic != kPeerMetaMagic || m.layout_version != kPeerMetaLayoutVersion) {
      fail_loud("init", "PeerMeta magic or layout_version mismatch");
    }
    if (m.rank != r || m.world_size != cfg.world_size) {
      fail_loud("init", "PeerMeta rank or world_size mismatch");
    }
    if (m.data_bytes != cfg.data_bytes || m.ctrl_bytes != cfg.ctrl_bytes ||
        m.data_alloc_bytes != data_alloc_bytes || m.ctrl_alloc_bytes != ctrl_alloc_bytes) {
      fail_loud("init", "PeerMeta buffer size mismatch across ranks");
    }
    for (int j = r + 1; j < cfg.world_size; ++j) {
      if (std::memcmp(&m.gpu_uuid, &all_meta[j].gpu_uuid, sizeof(cudaUUID_t)) == 0) {
        fail_loud("init", "duplicate GPU UUID detected across ranks");
      }
    }
  }

  for (int r = 0; r < cfg.world_size; ++r) {
    if (r == cfg.rank) continue;
    const int peer_dev = find_device_by_uuid(all_meta[r].gpu_uuid, dev_count);
    if (peer_dev < 0) {
      fail_loud("init", "peer GPU UUID is not visible in local CUDA device list");
    }
    int can_ab = 0;
    int can_ba = 0;
    check_cuda(cudaDeviceCanAccessPeer(&can_ab, cfg.device_id, peer_dev),
               "cudaDeviceCanAccessPeer(local->peer)");
    check_cuda(cudaDeviceCanAccessPeer(&can_ba, peer_dev, cfg.device_id),
               "cudaDeviceCanAccessPeer(peer->local)");
    if (!can_ab || !can_ba) {
      fail_loud("init", "bidirectional P2P access not supported between peers");
    }
  }

  std::uint64_t local_data_va = 0;
  std::uint64_t local_ctrl_va = 0;
  alloc_and_map_local(data_alloc_bytes, gran, prop, cfg.device_id,
                      &data_handles_[cfg.rank], &local_data_va);
  alloc_and_map_local(ctrl_alloc_bytes, gran, prop, cfg.device_id,
                      &ctrl_handles_[cfg.rank], &local_ctrl_va);
  table_ = PeerTable{};
  table_.data[cfg.rank] = reinterpret_cast<void*>(local_data_va);
  table_.ctrl[cfg.rank] = reinterpret_cast<void*>(local_ctrl_va);
  check_cuda(cudaDeviceSynchronize(), "cudaDeviceSynchronize(zero-init)");

  int local_fds[2] = {-1, -1};
  check_cu(cuMemExportToShareableHandle(
               &local_fds[0],
               static_cast<CUmemGenericAllocationHandle>(data_handles_[cfg.rank]),
               CU_MEM_HANDLE_TYPE_POSIX_FILE_DESCRIPTOR, 0),
           "cuMemExportToShareableHandle(data)");
  check_cu(cuMemExportToShareableHandle(
               &local_fds[1],
               static_cast<CUmemGenericAllocationHandle>(ctrl_handles_[cfg.rank]),
               CU_MEM_HANDLE_TYPE_POSIX_FILE_DESCRIPTOR, 0),
           "cuMemExportToShareableHandle(ctrl)");

  int recv_fds[kMaxRanks * 2];
  for (int i = 0; i < kMaxRanks * 2; ++i) recv_fds[i] = -1;
  bootstrap_.allgather_fds(local_fds, 2, recv_fds);

  ::close(local_fds[0]);
  ::close(local_fds[1]);
  ::close(recv_fds[cfg.rank * 2 + 0]);
  ::close(recv_fds[cfg.rank * 2 + 1]);
  recv_fds[cfg.rank * 2 + 0] = -1;
  recv_fds[cfg.rank * 2 + 1] = -1;

  for (int r = 0; r < cfg.world_size; ++r) {
    if (r == cfg.rank) continue;
    std::uint64_t peer_data_va = 0;
    std::uint64_t peer_ctrl_va = 0;
    import_and_map_remote(recv_fds[r * 2 + 0], data_alloc_bytes, gran, cfg.device_id,
                          &data_handles_[r], &peer_data_va);
    import_and_map_remote(recv_fds[r * 2 + 1], ctrl_alloc_bytes, gran, cfg.device_id,
                          &ctrl_handles_[r], &peer_ctrl_va);
    table_.data[r] = reinterpret_cast<void*>(peer_data_va);
    table_.ctrl[r] = reinterpret_cast<void*>(peer_ctrl_va);
    recv_fds[r * 2 + 0] = -1;
    recv_fds[r * 2 + 1] = -1;
  }

  bootstrap_.barrier();

  table_.data_bytes = cfg.data_bytes;
  table_.ctrl_bytes = cfg.ctrl_bytes;
  table_.data_alloc_bytes = data_alloc_bytes;
  table_.ctrl_alloc_bytes = ctrl_alloc_bytes;
  table_.rank = cfg.rank;
  table_.world_size = cfg.world_size;
  table_.device_id = cfg.device_id;
  initialized_ = true;
}

void CommResources::destroy() noexcept {
  if (!initialized_) return;
  initialized_ = false;

  const int my_rank = table_.rank;
  const int ws = table_.world_size;
  const std::size_t data_alloc = table_.data_alloc_bytes;
  const std::size_t ctrl_alloc = table_.ctrl_alloc_bytes;

  // 1. Wait for all peers (caller must have drained streams/Graphs before destroy).
  if (bootstrap_.is_open()) bootstrap_.barrier();

  // 2. Unmap and release all remote peer mappings.
  for (int r = 0; r < ws; ++r) {
    if (r == my_rank) continue;
    std::uint64_t ctrl_va = reinterpret_cast<std::uint64_t>(table_.ctrl[r]);
    std::uint64_t data_va = reinterpret_cast<std::uint64_t>(table_.data[r]);
    release_mapping(ctrl_va, ctrl_handles_[r], ctrl_alloc);
    release_mapping(data_va, data_handles_[r], data_alloc);
  }

  // 3. Wait until all peers have unmapped/released our local memory.
  if (bootstrap_.is_open()) bootstrap_.barrier();

  // 4. Unmap and release local ctrl and data allocations.
  std::uint64_t local_ctrl_va = reinterpret_cast<std::uint64_t>(table_.ctrl[my_rank]);
  std::uint64_t local_data_va = reinterpret_cast<std::uint64_t>(table_.data[my_rank]);
  release_mapping(local_ctrl_va, ctrl_handles_[my_rank], ctrl_alloc);
  release_mapping(local_data_va, data_handles_[my_rank], data_alloc);

  // 5. Close bootstrap sockets (rank 0 unlinks UDS path).
  bootstrap_.close();

  table_ = PeerTable{};
}

}  // namespace minicomm
