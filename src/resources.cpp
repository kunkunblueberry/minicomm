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
  std::atomic<std::uint64_t> counts[11]{};
};

static RuntimeGate g_runtime_gate{};

extern "C" void minicomm_on_wrapped_call(int kind, const char* fn_name) noexcept {
  if (kind >= 0 && kind < 11) {
    g_runtime_gate.counts[kind].fetch_add(1, std::memory_order_relaxed);
  }
  if (g_runtime_gate.frozen.load(std::memory_order_acquire)) {
    std::fprintf(stderr, "[minicomm][iron-cage] FATAL: %s called after freeze_runtime()\n",
                 fn_name);
    std::fflush(stderr);
    std::abort();
  }
}

void freeze_runtime() noexcept { g_runtime_gate.frozen.store(true, std::memory_order_release); }
bool is_runtime_frozen() noexcept { return g_runtime_gate.frozen.load(std::memory_order_acquire); }
void reset_runtime_freeze_for_test() noexcept {
  g_runtime_gate.frozen.store(false, std::memory_order_release);
}

WrapStats wrap_stats() noexcept {
  auto ld = [](int k) { return g_runtime_gate.counts[k].load(std::memory_order_relaxed); };
  return WrapStats{ld(0), ld(1), ld(2), ld(3), ld(4), ld(5), ld(6), ld(7), ld(8), ld(9), ld(10)};
}

namespace {

constexpr std::uint32_t kPeerMetaMagic = 0x4D43564Du;  // "MCVM"
constexpr std::uint32_t kPeerMetaLayoutVersion = 2u;

struct PeerMeta {
  std::uint32_t magic;
  std::uint32_t layout_version;
  int rank;
  int world_size;
  int device_id;
  cudaUUID_t gpu_uuid;
};

struct BufferMeta {
  std::uint32_t kind;
  std::size_t bytes;
  std::size_t alloc_bytes;
  std::size_t base_size;
  std::size_t offset;
  cudaIpcMemHandle_t ipc_handle;
};

static_assert(std::is_trivially_copyable_v<PeerMeta>, "PeerMeta must be POD");
static_assert(std::is_trivially_copyable_v<BufferMeta>, "BufferMeta must be POD");

[[noreturn]] void fail_loud(const char* op, const char* msg) {
  std::fprintf(stderr, "[minicomm][resources] FATAL %s: %s\n", op, msg);
  std::fflush(stderr);
  std::abort();
}

void check_cuda(cudaError_t err, const char* op) {
  if (err != cudaSuccess) {
    std::fprintf(stderr, "[minicomm][resources] FATAL %s: %s (%d)\n", op, cudaGetErrorString(err),
                 static_cast<int>(err));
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

CUmemAllocationProp make_vmm_prop(int device_id) {
  CUmemAllocationProp prop{};
  prop.type = CU_MEM_ALLOCATION_TYPE_PINNED;
  prop.location.type = CU_MEM_LOCATION_TYPE_DEVICE;
  prop.location.id = device_id;
  prop.requestedHandleTypes = CU_MEM_HANDLE_TYPE_POSIX_FILE_DESCRIPTOR;
  return prop;
}

CUdeviceptr map_vmm_handle(CUmemGenericAllocationHandle handle, std::size_t alloc_bytes,
                           std::size_t gran, int device_id) {
  CUdeviceptr va = 0;
  check_cu(cuMemAddressReserve(&va, alloc_bytes, gran, 0, 0), "cuMemAddressReserve");
  check_cu(cuMemMap(va, alloc_bytes, 0, handle, 0), "cuMemMap");
  CUmemAccessDesc access{};
  access.location.type = CU_MEM_LOCATION_TYPE_DEVICE;
  access.location.id = device_id;
  access.flags = CU_MEM_ACCESS_FLAGS_PROT_READWRITE;
  check_cu(cuMemSetAccess(va, alloc_bytes, &access, 1), "cuMemSetAccess");
  return va;
}

void import_and_map_remote(int fd, std::size_t alloc_bytes, std::size_t gran, int my_device_id,
                           std::uint64_t* out_handle, std::uint64_t* out_va) {
  CUmemGenericAllocationHandle handle = 0;
  const CUresult rc = cuMemImportFromShareableHandle(
      &handle, reinterpret_cast<void*>(static_cast<std::uintptr_t>(fd)),
      CU_MEM_HANDLE_TYPE_POSIX_FILE_DESCRIPTOR);
  ::close(fd);
  check_cu(rc, "cuMemImportFromShareableHandle");
  *out_handle = static_cast<std::uint64_t>(handle);
  *out_va = static_cast<std::uint64_t>(map_vmm_handle(handle, alloc_bytes, gran, my_device_id));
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
    if (std::memcmp(&p.uuid, &target_uuid, sizeof(cudaUUID_t)) == 0) return d;
  }
  return -1;
}

}  // namespace

CommResources::CommResources() noexcept = default;
CommResources::~CommResources() noexcept { destroy(); }

void CommResources::init(const ResourceConfig& cfg) {
  if (initialized_) fail_loud("init", "CommResources already initialized");
  if (is_runtime_frozen()) fail_loud("init", "called after freeze_runtime()");
  if (cfg.world_size < 1 || cfg.world_size > kMaxRanks) fail_loud("init", "world_size out of [1, 8]");
  if (cfg.rank < 0 || cfg.rank >= cfg.world_size) fail_loud("init", "rank out of [0, world_size)");
  if (cfg.device_id < 0) fail_loud("init", "device_id must be >= 0");

  int dev_count = 0;
  check_cuda(cudaGetDeviceCount(&dev_count), "cudaGetDeviceCount");
  if (cfg.device_id >= dev_count) fail_loud("init", "device_id >= visible GPU count");

  check_cuda(cudaSetDevice(cfg.device_id), "cudaSetDevice");
  check_cuda(cudaFree(nullptr), "cudaFree(0)");
  check_cu(cuInit(0), "cuInit");

  CUdevice cu_dev = 0;
  check_cu(cuDeviceGet(&cu_dev, cfg.device_id), "cuDeviceGet");
  int vmm_ok = 0;
  int fd_ok = 0;
  check_cu(cuDeviceGetAttribute(&vmm_ok, CU_DEVICE_ATTRIBUTE_VIRTUAL_MEMORY_MANAGEMENT_SUPPORTED,
                                cu_dev),
           "cuDeviceGetAttribute(VMM)");
  check_cu(cuDeviceGetAttribute(&fd_ok,
                                CU_DEVICE_ATTRIBUTE_HANDLE_TYPE_POSIX_FILE_DESCRIPTOR_SUPPORTED,
                                cu_dev),
           "cuDeviceGetAttribute(POSIX_FD)");
  if (!vmm_ok || !fd_ok) fail_loud("init", "GPU lacks CUDA VMM or POSIX FD support");

  const CUmemAllocationProp prop = make_vmm_prop(cfg.device_id);
  check_cu(cuMemGetAllocationGranularity(&gran_, &prop, CU_MEM_ALLOC_GRANULARITY_MINIMUM),
           "cuMemGetAllocationGranularity");

  bootstrap_.init(cfg.rank, cfg.world_size, cfg.uds_path, cfg.timeout_ms);

  cudaDeviceProp dev_prop{};
  check_cuda(cudaGetDeviceProperties(&dev_prop, cfg.device_id), "cudaGetDeviceProperties");
  PeerMeta my_meta{kPeerMetaMagic, kPeerMetaLayoutVersion, cfg.rank,
                   cfg.world_size, cfg.device_id,          dev_prop.uuid};
  PeerMeta all_meta[kMaxRanks]{};
  bootstrap_.allgather(&my_meta, all_meta, sizeof(PeerMeta));

  for (int r = 0; r < cfg.world_size; ++r) {
    const PeerMeta& m = all_meta[r];
    if (m.magic != kPeerMetaMagic || m.layout_version != kPeerMetaLayoutVersion ||
        m.rank != r || m.world_size != cfg.world_size) {
      fail_loud("init", "PeerMeta magic/version/rank/world_size mismatch");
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
    if (peer_dev < 0) fail_loud("init", "peer GPU UUID is not visible in local CUDA device list");
    int can_ab = 0;
    int can_ba = 0;
    check_cuda(cudaDeviceCanAccessPeer(&can_ab, cfg.device_id, peer_dev), "cudaDeviceCanAccessPeer");
    check_cuda(cudaDeviceCanAccessPeer(&can_ba, peer_dev, cfg.device_id), "cudaDeviceCanAccessPeer");
    if (!can_ab || !can_ba) fail_loud("init", "bidirectional P2P access not supported");
  }

  rank_ = cfg.rank;
  world_size_ = cfg.world_size;
  device_id_ = cfg.device_id;
  num_buffers_ = 0;
  frozen_ = false;
  initialized_ = true;
}

int CommResources::alloc_buffer(std::size_t bytes) {
  if (!initialized_) fail_loud("alloc_buffer", "CommResources is not initialized");
  if (frozen_ || is_runtime_frozen()) fail_loud("alloc_buffer", "called after freeze()");
  if (bytes == 0) fail_loud("alloc_buffer", "bytes must be > 0");
  if (num_buffers_ >= kMaxBuffers) fail_loud("alloc_buffer", "exceeded kMaxBuffers");

  const std::size_t alloc_bytes = align_up(bytes, gran_);
  BufferMeta my_meta{static_cast<std::uint32_t>(BufferKind::OwnedVmm), bytes, alloc_bytes,
                     alloc_bytes, 0, {}};
  BufferMeta all_meta[kMaxRanks]{};
  bootstrap_.allgather(&my_meta, all_meta, sizeof(BufferMeta));
  for (int r = 0; r < world_size_; ++r) {
    if (all_meta[r].kind != my_meta.kind) fail_loud("alloc_buffer", "buffer kind mismatch");
    if (all_meta[r].bytes != bytes || all_meta[r].alloc_bytes != alloc_bytes) {
      fail_loud("alloc_buffer", "buffer size mismatch across ranks");
    }
  }

  BufferSlot& slot = buffers_[num_buffers_];
  slot = BufferSlot{};

  const CUmemAllocationProp prop = make_vmm_prop(device_id_);
  CUmemGenericAllocationHandle local_h = 0;
  check_cu(cuMemCreate(&local_h, alloc_bytes, &prop, 0), "cuMemCreate");
  const CUdeviceptr local_va = map_vmm_handle(local_h, alloc_bytes, gran_, device_id_);
  check_cuda(cudaMemset(reinterpret_cast<void*>(local_va), 0, alloc_bytes), "cudaMemset");
  check_cuda(cudaDeviceSynchronize(), "cudaDeviceSynchronize(zero-init)");

  int local_fd = -1;
  check_cu(cuMemExportToShareableHandle(&local_fd, local_h,
                                        CU_MEM_HANDLE_TYPE_POSIX_FILE_DESCRIPTOR, 0),
           "cuMemExportToShareableHandle");

  int recv_fds[kMaxRanks];
  for (int i = 0; i < kMaxRanks; ++i) recv_fds[i] = -1;
  bootstrap_.allgather_fds(&local_fd, 1, recv_fds);
  ::close(local_fd);
  ::close(recv_fds[rank_]);
  recv_fds[rank_] = -1;

  slot.handles[rank_] = static_cast<std::uint64_t>(local_h);
  slot.peer_base[rank_] = reinterpret_cast<void*>(local_va);
  slot.peer_alloc_bytes[rank_] = alloc_bytes;
  slot.view.ptrs[rank_] = slot.peer_base[rank_];

  for (int r = 0; r < world_size_; ++r) {
    if (r == rank_) continue;
    std::uint64_t peer_va = 0;
    import_and_map_remote(recv_fds[r], alloc_bytes, gran_, device_id_, &slot.handles[r], &peer_va);
    slot.peer_base[r] = reinterpret_cast<void*>(peer_va);
    slot.peer_alloc_bytes[r] = alloc_bytes;
    slot.view.ptrs[r] = slot.peer_base[r];
    recv_fds[r] = -1;
  }

  slot.kind = BufferKind::OwnedVmm;
  slot.view.bytes = bytes;
  slot.view.alloc_bytes = alloc_bytes;
  slot.view.rank = rank_;
  slot.view.world_size = world_size_;
  slot.view.device_id = device_id_;

  bootstrap_.barrier();
  return num_buffers_++;
}

int CommResources::register_buffer(void* local_ptr, std::size_t bytes) {
  if (!initialized_) fail_loud("register_buffer", "CommResources is not initialized");
  if (frozen_ || is_runtime_frozen()) fail_loud("register_buffer", "called after freeze()");
  if (local_ptr == nullptr || bytes == 0) fail_loud("register_buffer", "null ptr or zero bytes");
  if (num_buffers_ >= kMaxBuffers) fail_loud("register_buffer", "exceeded kMaxBuffers");

  cudaPointerAttributes attr{};
  check_cuda(cudaPointerGetAttributes(&attr, local_ptr), "cudaPointerGetAttributes");
  if (attr.type != cudaMemoryTypeDevice || attr.device != device_id_) {
    fail_loud("register_buffer", "local_ptr must be device memory on this rank's device_id");
  }

  CUdeviceptr base = 0;
  std::size_t base_size = 0;
  check_cu(cuMemGetAddressRange(&base, &base_size, reinterpret_cast<CUdeviceptr>(local_ptr)),
           "cuMemGetAddressRange");
  const std::uintptr_t ptr_addr = reinterpret_cast<std::uintptr_t>(local_ptr);
  const std::uintptr_t base_addr = static_cast<std::uintptr_t>(base);
  if (ptr_addr < base_addr) fail_loud("register_buffer", "pointer below base address");
  const std::size_t offset = static_cast<std::size_t>(ptr_addr - base_addr);
  if (offset > base_size || bytes > base_size - offset) {
    fail_loud("register_buffer", "offset + bytes exceeds base allocation size");
  }

  unsigned int is_legacy_ipc = 0;
  check_cu(cuPointerGetAttribute(&is_legacy_ipc, CU_POINTER_ATTRIBUTE_IS_LEGACY_CUDA_IPC_CAPABLE,
                                 base),
           "cuPointerGetAttribute(IS_LEGACY_CUDA_IPC_CAPABLE)");

  CUmemGenericAllocationHandle retained_h = 0;
  int local_fd = -1;
  BufferMeta my_meta{0, bytes, base_size, base_size, offset, {}};
  if (is_legacy_ipc != 0u) {
    check_cuda(cudaIpcGetMemHandle(&my_meta.ipc_handle, reinterpret_cast<void*>(base)),
               "cudaIpcGetMemHandle");
    my_meta.kind = static_cast<std::uint32_t>(BufferKind::ExtCudaIpc);
  } else {
    check_cu(cuMemRetainAllocationHandle(&retained_h, reinterpret_cast<void*>(base)),
             "cuMemRetainAllocationHandle");
    if (cuMemExportToShareableHandle(&local_fd, retained_h,
                                     CU_MEM_HANDLE_TYPE_POSIX_FILE_DESCRIPTOR, 0) != CUDA_SUCCESS) {
      (void)cuMemRelease(retained_h);
      fail_loud("register_buffer", "external VMM buffer is not POSIX FD shareable");
    }
    my_meta.kind = static_cast<std::uint32_t>(BufferKind::ExtVmm);
  }

  BufferMeta all_meta[kMaxRanks]{};
  bootstrap_.allgather(&my_meta, all_meta, sizeof(BufferMeta));
  for (int r = 0; r < world_size_; ++r) {
    if (all_meta[r].kind != my_meta.kind || all_meta[r].bytes != bytes ||
        all_meta[r].offset > all_meta[r].base_size ||
        all_meta[r].bytes > all_meta[r].base_size - all_meta[r].offset) {
      if (local_fd >= 0) ::close(local_fd);
      if (retained_h != 0) (void)cuMemRelease(retained_h);
      fail_loud("register_buffer", "buffer kind, size, or bounds mismatch across ranks");
    }
  }

  BufferSlot& slot = buffers_[num_buffers_];
  slot = BufferSlot{};
  slot.kind = static_cast<BufferKind>(my_meta.kind);
  slot.peer_base[rank_] = reinterpret_cast<void*>(base);
  slot.peer_alloc_bytes[rank_] = base_size;
  slot.view.ptrs[rank_] = local_ptr;

  if (slot.kind == BufferKind::ExtVmm) {
    slot.handles[rank_] = static_cast<std::uint64_t>(retained_h);
    int recv_fds[kMaxRanks];
    for (int i = 0; i < kMaxRanks; ++i) recv_fds[i] = -1;
    bootstrap_.allgather_fds(&local_fd, 1, recv_fds);
    ::close(local_fd);
    ::close(recv_fds[rank_]);
    recv_fds[rank_] = -1;

    for (int r = 0; r < world_size_; ++r) {
      if (r == rank_) continue;
      std::uint64_t peer_va = 0;
      import_and_map_remote(recv_fds[r], all_meta[r].base_size, gran_, device_id_,
                            &slot.handles[r], &peer_va);
      slot.peer_base[r] = reinterpret_cast<void*>(peer_va);
      slot.peer_alloc_bytes[r] = all_meta[r].base_size;
      slot.view.ptrs[r] = static_cast<std::uint8_t*>(slot.peer_base[r]) + all_meta[r].offset;
      recv_fds[r] = -1;
    }
  } else {
    for (int r = 0; r < world_size_; ++r) {
      if (r == rank_) continue;
      void* peer_base = nullptr;
      check_cuda(cudaIpcOpenMemHandle(&peer_base, all_meta[r].ipc_handle,
                                      cudaIpcMemLazyEnablePeerAccess),
                 "cudaIpcOpenMemHandle");
      slot.peer_base[r] = peer_base;
      slot.peer_alloc_bytes[r] = all_meta[r].base_size;
      slot.view.ptrs[r] = static_cast<std::uint8_t*>(peer_base) + all_meta[r].offset;
    }
  }

  slot.view.bytes = bytes;
  slot.view.alloc_bytes = bytes;
  slot.view.rank = rank_;
  slot.view.world_size = world_size_;
  slot.view.device_id = device_id_;

  bootstrap_.barrier();
  return num_buffers_++;
}

PeerBufferView CommResources::buffer_view(int buf_id) const noexcept {
  if (!initialized_ || buf_id < 0 || buf_id >= num_buffers_) {
    fail_loud("buffer_view", "invalid buf_id or CommResources not initialized");
  }
  return buffers_[buf_id].view;
}

void CommResources::freeze() {
  if (!initialized_) fail_loud("freeze", "CommResources is not initialized");
  if (frozen_ || is_runtime_frozen()) fail_loud("freeze", "already frozen");
  bootstrap_.barrier();
  frozen_ = true;
  freeze_runtime();
}

void CommResources::barrier() {
  if (!initialized_) fail_loud("barrier", "CommResources is not initialized");
  if (frozen_ || is_runtime_frozen()) {
    fail_loud("barrier", "CommResources::barrier() called after freeze_runtime()");
  }
  bootstrap_.barrier();
}

void CommResources::destroy() noexcept {
  if (!initialized_) return;
  const bool was_frozen = frozen_;
  initialized_ = false;
  frozen_ = false;
  if (was_frozen) {
    g_runtime_gate.frozen.store(false, std::memory_order_release);
  }

  if (bootstrap_.is_open()) bootstrap_.barrier();

  for (int i = num_buffers_ - 1; i >= 0; --i) {
    BufferSlot& slot = buffers_[i];
    for (int r = 0; r < world_size_; ++r) {
      if (r == rank_) continue;
      if (slot.kind == BufferKind::OwnedVmm || slot.kind == BufferKind::ExtVmm) {
        std::uint64_t va = reinterpret_cast<std::uint64_t>(slot.peer_base[r]);
        release_mapping(va, slot.handles[r], slot.peer_alloc_bytes[r]);
        slot.peer_base[r] = nullptr;
      } else if (slot.kind == BufferKind::ExtCudaIpc && slot.peer_base[r] != nullptr) {
        (void)cudaIpcCloseMemHandle(slot.peer_base[r]);
        slot.peer_base[r] = nullptr;
      }
      slot.view.ptrs[r] = nullptr;
    }
  }

  if (bootstrap_.is_open()) bootstrap_.barrier();

  for (int i = num_buffers_ - 1; i >= 0; --i) {
    BufferSlot& slot = buffers_[i];
    if (slot.kind == BufferKind::OwnedVmm) {
      std::uint64_t va = reinterpret_cast<std::uint64_t>(slot.peer_base[rank_]);
      release_mapping(va, slot.handles[rank_], slot.peer_alloc_bytes[rank_]);
    } else if (slot.kind == BufferKind::ExtVmm && slot.handles[rank_] != 0) {
      (void)cuMemRelease(static_cast<CUmemGenericAllocationHandle>(slot.handles[rank_]));
      slot.handles[rank_] = 0;
    }
    slot = BufferSlot{};
  }

  bootstrap_.close();
  num_buffers_ = 0;
  rank_ = 0;
  world_size_ = 0;
  device_id_ = 0;
  gran_ = 0;
}

}  // namespace minicomm
