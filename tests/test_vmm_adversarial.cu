#include "minicomm/resources.hpp"

#include <cuda.h>
#include <cuda_runtime.h>
#include <dirent.h>
#include <poll.h>
#include <pthread.h>
#include <signal.h>
#include <sys/socket.h>
#include <sys/wait.h>
#include <unistd.h>

#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>

namespace {

constexpr std::size_t kGuardBytes = 2048;
constexpr std::size_t kChunkBytes = 4096;
constexpr std::size_t kSlotStride = kGuardBytes + kChunkBytes + kGuardBytes;  // 8192
constexpr std::size_t kRegionBytes = static_cast<std::size_t>(minicomm::kMaxRanks) * kSlotStride;
constexpr std::uint8_t kCanaryByte = 0xA5u;
constexpr int kLeakCycles = 30;

struct ExtVmmAlloc {
  CUdeviceptr va = 0;
  CUmemGenericAllocationHandle handle = 0;
  std::size_t total_bytes = 0;
};

ExtVmmAlloc create_ext_vmm(int device_id, std::size_t min_bytes) {
  CUmemAllocationProp prop{};
  prop.type = CU_MEM_ALLOCATION_TYPE_PINNED;
  prop.location.type = CU_MEM_LOCATION_TYPE_DEVICE;
  prop.location.id = device_id;
  prop.requestedHandleTypes = CU_MEM_HANDLE_TYPE_POSIX_FILE_DESCRIPTOR;

  std::size_t gran = 0;
  if (cuMemGetAllocationGranularity(&gran, &prop, CU_MEM_ALLOC_GRANULARITY_MINIMUM) !=
          CUDA_SUCCESS ||
      gran == 0) {
    std::exit(30);
  }
  const std::size_t total_bytes = ((min_bytes + gran - 1) / gran) * gran;

  ExtVmmAlloc out{};
  out.total_bytes = total_bytes;
  if (cuMemCreate(&out.handle, total_bytes, &prop, 0) != CUDA_SUCCESS ||
      cuMemAddressReserve(&out.va, total_bytes, gran, 0, 0) != CUDA_SUCCESS ||
      cuMemMap(out.va, total_bytes, 0, out.handle, 0) != CUDA_SUCCESS) {
    std::exit(31);
  }
  CUmemAccessDesc access{};
  access.location.type = CU_MEM_LOCATION_TYPE_DEVICE;
  access.location.id = device_id;
  access.flags = CU_MEM_ACCESS_FLAGS_PROT_READWRITE;
  if (cuMemSetAccess(out.va, total_bytes, &access, 1) != CUDA_SUCCESS) {
    std::exit(32);
  }
  return out;
}

void destroy_ext_vmm(ExtVmmAlloc& vmm) {
  if (vmm.va != 0) {
    (void)cuMemUnmap(vmm.va, vmm.total_bytes);
    (void)cuMemAddressFree(vmm.va, vmm.total_bytes);
    vmm.va = 0;
  }
  if (vmm.handle != 0) {
    (void)cuMemRelease(vmm.handle);
    vmm.handle = 0;
  }
  vmm.total_bytes = 0;
}

__host__ __device__ inline std::uint32_t pattern_word(int src, int dst, std::uint32_t word_idx,
                                                      int buf_id) {
  const std::uint32_t tag = (0xB0u + static_cast<std::uint32_t>(buf_id & 0xF)) << 24;
  const std::uint32_t v = tag | (static_cast<std::uint32_t>(src & 0xF) << 20) |
                          (static_cast<std::uint32_t>(dst & 0xF) << 16) |
                          ((word_idx * 2654435761u) & 0xFFFFu);
  return v == 0xA5A5A5A5u ? (v ^ 0x1u) : v;
}

__global__ void mixed_all_pairs_write_kernel(minicomm::PeerBufferView owned_v,
                                             minicomm::PeerBufferView ext_malloc_v,
                                             minicomm::PeerBufferView ext_vmm_v) {
  const std::uint32_t tid = blockIdx.x * blockDim.x + threadIdx.x;
  constexpr std::uint32_t kChunkWords =
      static_cast<std::uint32_t>(kChunkBytes / sizeof(std::uint32_t));
  if (tid >= kChunkWords) return;

  const int src = owned_v.rank;
  const std::size_t byte_off = static_cast<std::size_t>(src) * kSlotStride + kGuardBytes;
  for (int dst = 0; dst < owned_v.world_size; ++dst) {
    if (owned_v.world_size > 1 && dst == src) continue;
    auto* owned_dst = reinterpret_cast<std::uint32_t*>(
        static_cast<std::uint8_t*>(owned_v.ptrs[dst]) + byte_off);
    auto* malloc_dst = reinterpret_cast<std::uint32_t*>(
        static_cast<std::uint8_t*>(ext_malloc_v.ptrs[dst]) + byte_off);
    auto* vmm_dst = reinterpret_cast<std::uint32_t*>(
        static_cast<std::uint8_t*>(ext_vmm_v.ptrs[dst]) + byte_off);
    owned_dst[tid] = pattern_word(src, dst, tid, 0);
    malloc_dst[tid] = pattern_word(src, dst, tid, 1);
    vmm_dst[tid] = pattern_word(src, dst, tid, 2);
  }
}

__global__ void verify_alloc_with_guards_kernel(const std::uint8_t* alloc_base,
                                                std::size_t alloc_bytes, std::size_t slice_offset,
                                                int my_rank, int world_size, int buf_id,
                                                int* out_errors) {
  const std::size_t tid = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  const std::size_t stride = static_cast<std::size_t>(gridDim.x) * blockDim.x;
  const std::size_t total_words = alloc_bytes / sizeof(std::uint32_t);
  const auto* words = reinterpret_cast<const std::uint32_t*>(alloc_base);

  for (std::size_t w = tid; w < total_words; w += stride) {
    const std::size_t byte_pos = w * sizeof(std::uint32_t);
    std::uint32_t expected = 0xA5A5A5A5u;
    if (byte_pos >= slice_offset && byte_pos < slice_offset + kRegionBytes) {
      const std::size_t rel = byte_pos - slice_offset;
      const int slot = static_cast<int>(rel / kSlotStride);
      const std::size_t in_slot = rel % kSlotStride;
      const bool active_slot =
          (world_size == 1) ? (slot == 0) : (slot < world_size && slot != my_rank);
      if (active_slot && in_slot >= kGuardBytes && in_slot < kGuardBytes + kChunkBytes) {
        const std::uint32_t word_idx =
            static_cast<std::uint32_t>((in_slot - kGuardBytes) / sizeof(std::uint32_t));
        expected = pattern_word(slot, my_rank, word_idx, buf_id);
      }
    }
    if (words[w] != expected) {
      atomicAdd(out_errors, 1);
    }
  }
}

int verify_one_buffer(const void* alloc_base, std::size_t alloc_bytes, std::size_t slice_offset,
                      int my_rank, int world_size, int buf_id, cudaStream_t stream, int* d_errors) {
  if (cudaMemsetAsync(d_errors, 0, sizeof(int), stream) != cudaSuccess) return -1;
  verify_alloc_with_guards_kernel<<<128, 256, 0, stream>>>(
      static_cast<const std::uint8_t*>(alloc_base), alloc_bytes, slice_offset, my_rank, world_size,
      buf_id, d_errors);
  if (cudaGetLastError() != cudaSuccess || cudaStreamSynchronize(stream) != cudaSuccess) {
    return -2;
  }
  int h_errors = -1;
  if (cudaMemcpy(&h_errors, d_errors, sizeof(int), cudaMemcpyDeviceToHost) != cudaSuccess) {
    return -3;
  }
  return h_errors;
}

int count_open_fds() {
  DIR* dir = ::opendir("/proc/self/fd");
  if (!dir) return -1;
  int count = 0;
  while (dirent* ent = ::readdir(dir)) {
    if (ent->d_name[0] == '.') continue;
    ++count;
  }
  ::closedir(dir);
  return count;
}

bool wait_pid_timeout(pid_t pid, int timeout_ms, int* out_status) {
  using Clock = std::chrono::steady_clock;
  const auto deadline = Clock::now() + std::chrono::milliseconds(timeout_ms);
  for (;;) {
    int st = 0;
    const pid_t rc = ::waitpid(pid, &st, WNOHANG);
    if (rc == pid) {
      *out_status = st;
      return true;
    }
    if (rc < 0) return false;
    if (Clock::now() >= deadline) {
      ::kill(pid, SIGKILL);
      ::waitpid(pid, &st, 0);
      *out_status = st;
      return false;
    }
    ::poll(nullptr, 0, 10);
  }
}

void run_mixed_cycle_child(int rank, int world_size, const std::string& uds_path,
                           cudaStream_t stream, int* d_errors, bool use_freeze_and_survival) {
  // Asymmetric non-zero offsets across ranks to catch wrong-rank offset indexing.
  const std::size_t ext_malloc_off = 4096u + static_cast<std::size_t>(rank) * 4096u;
  const std::size_t ext_malloc_tail = 4096u + static_cast<std::size_t>(rank & 1) * 4096u;
  const std::size_t ext_malloc_total = ext_malloc_off + kRegionBytes + ext_malloc_tail;

  const std::size_t ext_vmm_off = 65536u + static_cast<std::size_t>(rank) * 4096u;
  const std::size_t ext_vmm_min = ext_vmm_off + kRegionBytes + 8192u;

  void* ext_malloc_base = nullptr;
  if (cudaMalloc(&ext_malloc_base, ext_malloc_total) != cudaSuccess) std::exit(33);
  ExtVmmAlloc ext_vmm = create_ext_vmm(rank, ext_vmm_min);
  void* ext_vmm_base = reinterpret_cast<void*>(ext_vmm.va);

  // Separate test-only sync channel used after res.freeze() (since res.barrier() aborts if frozen).
  minicomm::Bootstrap test_sync;
  if (use_freeze_and_survival) {
    test_sync.init(rank, world_size, uds_path + ".sync", 10000);
  }

  minicomm::ResourceConfig cfg{};
  cfg.rank = rank;
  cfg.world_size = world_size;
  cfg.device_id = rank;
  cfg.uds_path = uds_path;
  cfg.timeout_ms = 10000;

  minicomm::CommResources res;
  res.init(cfg);
  const int owned_id = res.alloc_buffer(kRegionBytes);
  const int ext_malloc_id = res.register_buffer(
      static_cast<std::uint8_t*>(ext_malloc_base) + ext_malloc_off, kRegionBytes);
  const int ext_vmm_id = res.register_buffer(
      static_cast<std::uint8_t*>(ext_vmm_base) + ext_vmm_off, kRegionBytes);
  if (owned_id != 0 || ext_malloc_id != 1 || ext_vmm_id != 2 || res.num_buffers() != 3) {
    std::fprintf(stderr, "rank %d: unexpected buffer ids/count\n", rank);
    std::exit(34);
  }

  const minicomm::PeerBufferView owned_v = res.buffer_view(owned_id);
  const minicomm::PeerBufferView ext_malloc_v = res.buffer_view(ext_malloc_id);
  const minicomm::PeerBufferView ext_vmm_v = res.buffer_view(ext_vmm_id);

  // Poison entire Owned VMM + entire External allocations (including before/after guards) with 0xA5.
  if (cudaMemsetAsync(owned_v.ptrs[rank], kCanaryByte, owned_v.alloc_bytes, stream) !=
          cudaSuccess ||
      cudaMemsetAsync(ext_malloc_base, kCanaryByte, ext_malloc_total, stream) != cudaSuccess ||
      cudaMemsetAsync(ext_vmm_base, kCanaryByte, ext_vmm.total_bytes, stream) != cudaSuccess ||
      cudaStreamSynchronize(stream) != cudaSuccess) {
    std::fprintf(stderr, "rank %d: pre-poison failed\n", rank);
    std::exit(35);
  }

  res.barrier();

  if (use_freeze_and_survival) {
    res.freeze();
    if (!res.is_frozen() || !minicomm::is_runtime_frozen()) {
      std::fprintf(stderr, "rank %d: freeze state not active\n", rank);
      std::exit(36);
    }
  }

  const minicomm::WrapStats before = minicomm::wrap_stats();
  mixed_all_pairs_write_kernel<<<4, 256, 0, stream>>>(owned_v, ext_malloc_v, ext_vmm_v);
  const cudaError_t launch_err = cudaGetLastError();
  const minicomm::WrapStats after = minicomm::wrap_stats();

  if (use_freeze_and_survival) {
    minicomm::reset_runtime_freeze_for_test();
  }

  if (launch_err != cudaSuccess) {
    std::fprintf(stderr, "rank %d: write kernel launch failed: %s\n", rank,
                 cudaGetErrorString(launch_err));
    std::exit(37);
  }
  if (use_freeze_and_survival && std::memcmp(&before, &after, sizeof(before)) != 0) {
    std::fprintf(stderr, "rank %d: wrap_stats changed during frozen kernel launch\n", rank);
    std::exit(38);
  }

  if (cudaStreamSynchronize(stream) != cudaSuccess) std::exit(39);
  if (use_freeze_and_survival) {
    test_sync.barrier();
  } else {
    res.barrier();
  }

  const int e0 = verify_one_buffer(owned_v.ptrs[rank], owned_v.alloc_bytes, 0, rank, world_size, 0,
                                   stream, d_errors);
  const int e1 = verify_one_buffer(ext_malloc_base, ext_malloc_total, ext_malloc_off, rank,
                                   world_size, 1, stream, d_errors);
  const int e2 = verify_one_buffer(ext_vmm_base, ext_vmm.total_bytes, ext_vmm_off, rank, world_size,
                                   2, stream, d_errors);
  if (e0 != 0 || e1 != 0 || e2 != 0) {
    std::fprintf(stderr,
                 "rank %d/%d: mixed all-pairs verify FAILED (owned=%d, ext_malloc=%d, ext_vmm=%d)\n",
                 rank, world_size, e0, e1, e2);
    std::exit(40);
  }

  res.destroy();
  if (use_freeze_and_survival) {
    test_sync.close();
  }

  // Post-destroy survival: user-owned external allocations must still be valid & intact on GPU.
  if (use_freeze_and_survival) {
    const int p1 = verify_one_buffer(ext_malloc_base, ext_malloc_total, ext_malloc_off, rank,
                                     world_size, 1, stream, d_errors);
    const int p2 = verify_one_buffer(ext_vmm_base, ext_vmm.total_bytes, ext_vmm_off, rank,
                                     world_size, 2, stream, d_errors);
    if (p1 != 0 || p2 != 0) {
      std::fprintf(stderr,
                   "rank %d/%d: post-destroy external buffer survival FAILED "
                   "(ext_malloc=%d, ext_vmm=%d)\n",
                   rank, world_size, p1, p2);
      std::exit(41);
    }
  }

  if (cudaFree(ext_malloc_base) != cudaSuccess) std::exit(42);
  destroy_ext_vmm(ext_vmm);
}

int test_mixed_all_pairs(int world_size) {
  const std::string uds_path =
      "/tmp/minicomm_adv_mixed_" + std::to_string(static_cast<long>(::getpid())) + "_w" +
      std::to_string(world_size) + ".sock";

  pid_t pids[minicomm::kMaxRanks]{};
  for (int r = 0; r < world_size; ++r) {
    const pid_t pid = ::fork();
    if (pid < 0) return 1;
    if (pid == 0) {
      if (cudaSetDevice(r) != cudaSuccess || cudaFree(nullptr) != cudaSuccess ||
          cuInit(0) != CUDA_SUCCESS) {
        std::exit(9);
      }
      cudaStream_t stream = nullptr;
      int* d_errors = nullptr;
      if (cudaStreamCreate(&stream) != cudaSuccess ||
          cudaMalloc(&d_errors, sizeof(int)) != cudaSuccess) {
        std::exit(9);
      }

      run_mixed_cycle_child(r, world_size, uds_path, stream, d_errors,
                            /*use_freeze_and_survival=*/true);

      cudaFree(d_errors);
      cudaStreamDestroy(stream);
      std::exit(0);
    }
    pids[r] = pid;
  }

  int fails = 0;
  for (int r = 0; r < world_size; ++r) {
    int st = 0;
    if (!wait_pid_timeout(pids[r], 30000, &st) || !WIFEXITED(st) || WEXITSTATUS(st) != 0) {
      std::fprintf(stderr, "[adv] mixed_all_pairs(W=%d) rank %d failed (status=0x%x)\n",
                   world_size, r, st);
      ++fails;
    }
  }
  if (world_size > 1 && ::access(uds_path.c_str(), F_OK) == 0) {
    std::fprintf(stderr, "[adv] mixed_all_pairs(W=%d) leaked UDS path %s\n", world_size,
                 uds_path.c_str());
    ::unlink(uds_path.c_str());
    ++fails;
  }
  if (fails == 0) {
    std::printf(
        "[adv] mixed_all_pairs (OwnedVMM+ExtMalloc+ExtVMM) + 0xA5 canary + res.freeze() (+0) + "
        "post-destroy survival W=%d PASS (%d edges x 3 bufs)\n",
        world_size, world_size == 1 ? 1 : world_size * (world_size - 1));
    std::fflush(stdout);
  }
  return fails;
}

int test_zero_leak_lifecycle(int world_size) {
  const std::string base_uds =
      "/tmp/minicomm_adv_leak_" + std::to_string(static_cast<long>(::getpid()));

  pid_t pids[minicomm::kMaxRanks]{};
  for (int r = 0; r < world_size; ++r) {
    const pid_t pid = ::fork();
    if (pid < 0) return 1;
    if (pid == 0) {
      if (cudaSetDevice(r) != cudaSuccess || cudaFree(nullptr) != cudaSuccess ||
          cuInit(0) != CUDA_SUCCESS) {
        std::exit(20);
      }
      cudaStream_t stream = nullptr;
      int* d_errors = nullptr;
      if (cudaStreamCreate(&stream) != cudaSuccess ||
          cudaMalloc(&d_errors, sizeof(int)) != cudaSuccess) {
        std::exit(21);
      }

      auto do_cycle = [&](int cycle_idx) {
        const std::string uds_path = base_uds + "_c" + std::to_string(cycle_idx) + ".sock";
        run_mixed_cycle_child(r, world_size, uds_path, stream, d_errors,
                              /*use_freeze_and_survival=*/false);
      };

      // Warmup 1 cycle to settle lazy driver allocations/fds.
      do_cycle(0);

      std::size_t free_base = 0;
      std::size_t total_mem = 0;
      if (cudaMemGetInfo(&free_base, &total_mem) != cudaSuccess) std::exit(22);
      const int fd_base = count_open_fds();
      if (fd_base < 0) std::exit(23);

      for (int c = 1; c <= kLeakCycles; ++c) {
        do_cycle(c);
      }

      std::size_t free_after = 0;
      if (cudaMemGetInfo(&free_after, &total_mem) != cudaSuccess) std::exit(24);
      const int fd_after = count_open_fds();

      const long long vram_delta =
          static_cast<long long>(free_after) - static_cast<long long>(free_base);
      const int fd_delta = fd_after - fd_base;
      if (vram_delta != 0 || fd_delta != 0) {
        std::fprintf(stderr,
                     "[adv] mixed leak rank %d: vram_delta=%lld bytes (base=%zu after=%zu), "
                     "fd_delta=%d (base=%d after=%d)\n",
                     r, vram_delta, free_base, free_after, fd_delta, fd_base, fd_after);
        std::exit(25);
      }

      cudaFree(d_errors);
      cudaStreamDestroy(stream);
      if (r == 0) {
        std::printf(
            "[adv] mixed_zero_leak_lifecycle (OwnedVMM+ExtVMM+ExtMalloc) W=%d cycles=%d PASS "
            "(vram_delta=0B, fd_delta=0)\n",
            world_size, kLeakCycles);
        std::fflush(stdout);
      }
      std::exit(0);
    }
    pids[r] = pid;
  }

  int fails = 0;
  for (int r = 0; r < world_size; ++r) {
    int st = 0;
    if (!wait_pid_timeout(pids[r], 60000, &st) || !WIFEXITED(st) || WEXITSTATUS(st) != 0) {
      std::fprintf(stderr, "[adv] mixed_zero_leak_lifecycle rank %d failed (status=0x%x)\n", r, st);
      ++fails;
    }
  }
  return fails;
}

std::string drain_fd(int fd) {
  std::string out;
  char buf[512];
  for (;;) {
    const ssize_t n = ::read(fd, buf, sizeof(buf));
    if (n > 0) {
      out.append(buf, static_cast<std::size_t>(n));
    } else if (n < 0 && errno == EINTR) {
      continue;
    } else {
      break;
    }
  }
  ::close(fd);
  return out;
}

int expect_sigabrt(const char* name, void (*fn)(), const char* expected_substr) {
  int err_pipe[2]{-1, -1};
  if (::pipe(err_pipe) != 0) return 1;
  const pid_t pid = ::fork();
  if (pid < 0) {
    ::close(err_pipe[0]);
    ::close(err_pipe[1]);
    return 1;
  }
  if (pid == 0) {
    ::close(err_pipe[0]);
    ::dup2(err_pipe[1], STDERR_FILENO);
    ::close(err_pipe[1]);
    fn();
    _exit(0);
  }
  ::close(err_pipe[1]);
  int st = 0;
  const bool done = wait_pid_timeout(pid, 5000, &st);
  const std::string err = drain_fd(err_pipe[0]);
  if (!done || !WIFSIGNALED(st) || WTERMSIG(st) != SIGABRT) {
    std::fprintf(stderr, "[adv] death test '%s' expected SIGABRT, got status=0x%x (stderr: %s)\n",
                 name, st, err.c_str());
    return 1;
  }
  if (expected_substr && err.find(expected_substr) == std::string::npos) {
    std::fprintf(stderr, "[adv] death test '%s' missing '%s' in stderr: %s\n", name,
                 expected_substr, err.c_str());
    return 1;
  }
  std::printf("[adv] death test '%s' PASS (SIGABRT, matched '%s')\n", name, expected_substr);
  std::fflush(stdout);
  return 0;
}

void* dummy_thread_entry(void* arg) { return arg; }

void trigger_wrap_cuda_malloc() {
  minicomm::freeze_runtime();
  void* p = nullptr;
  (void)cudaMalloc(&p, 64);
}

void trigger_wrap_cuda_malloc_async() {
  minicomm::freeze_runtime();
  void* p = nullptr;
  (void)cudaMallocAsync(&p, 64, nullptr);
}

void trigger_wrap_cuda_free_async() {
  minicomm::freeze_runtime();
  (void)cudaFreeAsync(nullptr, nullptr);
}

void trigger_wrap_cuda_host_alloc() {
  minicomm::freeze_runtime();
  void* p = nullptr;
  (void)cudaHostAlloc(&p, 64, cudaHostAllocDefault);
}

void trigger_wrap_cu_mem_alloc_v2() {
  minicomm::freeze_runtime();
  CUdeviceptr dptr = 0;
  (void)cuMemAlloc(&dptr, 64);
}

void trigger_wrap_cu_mem_free_v2() {
  minicomm::freeze_runtime();
  (void)cuMemFree(0);
}

void trigger_wrap_cu_mem_create() {
  minicomm::freeze_runtime();
  CUmemGenericAllocationHandle h = 0;
  CUmemAllocationProp prop{};
  (void)cuMemCreate(&h, 2u << 20, &prop, 0);
}

void trigger_wrap_cu_mem_address_reserve() {
  minicomm::freeze_runtime();
  CUdeviceptr va = 0;
  (void)cuMemAddressReserve(&va, 2u << 20, 0, 0, 0);
}

void trigger_wrap_cu_mem_unmap() {
  minicomm::freeze_runtime();
  (void)cuMemUnmap(0, 0);
}

void trigger_wrap_cuda_memcpy() {
  minicomm::freeze_runtime();
  int x = 0;
  int y = 0;
  (void)cudaMemcpy(&y, &x, sizeof(int), cudaMemcpyDeviceToHost);
}

void trigger_wrap_cuda_memcpy_async_d2h() {
  minicomm::freeze_runtime();
  int x = 0;
  int y = 0;
  (void)cudaMemcpyAsync(&y, &x, sizeof(int), cudaMemcpyDeviceToHost, nullptr);
}

void trigger_wrap_cuda_memcpy2d_async_d2h() {
  minicomm::freeze_runtime();
  int x = 0;
  int y = 0;
  (void)cudaMemcpy2DAsync(&y, sizeof(int), &x, sizeof(int), sizeof(int), 1,
                          cudaMemcpyDeviceToHost, nullptr);
}

void trigger_wrap_cuda_memset() {
  minicomm::freeze_runtime();
  int x = 0;
  (void)cudaMemset(&x, 0, sizeof(int));
}

void trigger_wrap_cuda_memset2d() {
  minicomm::freeze_runtime();
  int x = 0;
  (void)cudaMemset2D(&x, sizeof(int), 0, sizeof(int), 1);
}

void trigger_wrap_cuda_memset3d() {
  minicomm::freeze_runtime();
  int x = 0;
  cudaPitchedPtr pp = make_cudaPitchedPtr(&x, sizeof(int), 1, 1);
  cudaExtent ext = make_cudaExtent(sizeof(int), 1, 1);
  (void)cudaMemset3D(pp, 0, ext);
}

void trigger_wrap_cuda_stream_sync() {
  minicomm::freeze_runtime();
  (void)cudaStreamSynchronize(nullptr);
}

void trigger_wrap_cuda_event_sync() {
  minicomm::freeze_runtime();
  (void)cudaEventSynchronize(nullptr);
}

void trigger_wrap_cu_stream_sync() {
  minicomm::freeze_runtime();
  (void)cuStreamSynchronize(nullptr);
}

void trigger_wrap_cu_event_sync() {
  minicomm::freeze_runtime();
  (void)cuEventSynchronize(nullptr);
}

void trigger_wrap_cu_ctx_sync() {
  minicomm::freeze_runtime();
  (void)cuCtxSynchronize();
}

void trigger_wrap_socket() {
  minicomm::freeze_runtime();
  (void)::socket(AF_UNIX, SOCK_STREAM, 0);
}

void trigger_wrap_pthread_create() {
  minicomm::freeze_runtime();
  pthread_t tid{};
  (void)::pthread_create(&tid, nullptr, dummy_thread_entry, nullptr);
}

void trigger_frozen_barrier() {
  minicomm::ResourceConfig cfg{0, 1, 0, "", 1500};
  minicomm::CommResources res;
  res.init(cfg);
  res.freeze();
  res.barrier();
}

void trigger_frozen_alloc_buffer() {
  minicomm::ResourceConfig cfg{0, 1, 0, "", 1500};
  minicomm::CommResources res;
  res.init(cfg);
  res.freeze();
  (void)res.alloc_buffer(4096);
}

void trigger_frozen_register_buffer() {
  minicomm::ResourceConfig cfg{0, 1, 0, "", 1500};
  minicomm::CommResources res;
  res.init(cfg);
  void* p = nullptr;
  if (cudaMalloc(&p, 4096) != cudaSuccess) _exit(99);
  res.freeze();
  (void)res.register_buffer(p, 4096);
}

void trigger_double_freeze() {
  minicomm::ResourceConfig cfg{0, 1, 0, "", 1500};
  minicomm::CommResources res;
  res.init(cfg);
  res.freeze();
  res.freeze();
}

void trigger_register_oob_subslice() {
  minicomm::ResourceConfig cfg{0, 1, 0, "", 1500};
  minicomm::CommResources res;
  res.init(cfg);
  void* p = nullptr;
  if (cudaMalloc(&p, 8192) != cudaSuccess) _exit(99);
  CUdeviceptr base = 0;
  std::size_t base_size = 0;
  if (cuMemGetAddressRange(&base, &base_size, reinterpret_cast<CUdeviceptr>(p)) != CUDA_SUCCESS) {
    _exit(98);
  }
  constexpr std::size_t kOff = 4096;
  (void)res.register_buffer(static_cast<std::uint8_t*>(p) + kOff, base_size - kOff + 1);
}

void trigger_register_host_ptr() {
  minicomm::ResourceConfig cfg{0, 1, 0, "", 1500};
  minicomm::CommResources res;
  res.init(cfg);
  alignas(64) std::uint8_t host_buf[4096]{};
  (void)res.register_buffer(host_buf, sizeof(host_buf));
}

void trigger_exceed_max_buffers() {
  minicomm::ResourceConfig cfg{0, 1, 0, "", 1500};
  minicomm::CommResources res;
  res.init(cfg);
  for (int i = 0; i < minicomm::kMaxBuffers; ++i) {
    if (res.alloc_buffer(4096) != i) _exit(97);
  }
  (void)res.alloc_buffer(4096);
}

int test_frozen_destructor_without_reset() {
  const pid_t pid = ::fork();
  if (pid < 0) return 1;
  if (pid == 0) {
    void* ext_raw = nullptr;
    if (cudaMalloc(&ext_raw, 8192) != cudaSuccess) _exit(10);
    {
      minicomm::ResourceConfig cfg{0, 1, 0, "", 1500};
      minicomm::CommResources res;
      res.init(cfg);
      const int owned_id = res.alloc_buffer(4096);
      const int ext_id =
          res.register_buffer(static_cast<std::uint8_t*>(ext_raw) + 4096, 4096);
      const minicomm::PeerBufferView owned_v = res.buffer_view(owned_id);
      const minicomm::PeerBufferView ext_v = res.buffer_view(ext_id);
      if (owned_v.bytes != 4096 || ext_v.bytes != 4096 || ext_v.alloc_bytes != 4096) {
        _exit(11);
      }
      res.freeze();
      if (!res.is_frozen() || !minicomm::is_runtime_frozen()) _exit(12);
      // Controlled destructor teardown while frozen WITHOUT calling reset_runtime_freeze_for_test().
    }
    if (minicomm::is_runtime_frozen()) _exit(13);
    if (cudaFree(ext_raw) != cudaSuccess) _exit(14);
    _exit(0);
  }
  int st = 0;
  if (!wait_pid_timeout(pid, 5000, &st) || !WIFEXITED(st) || WEXITSTATUS(st) != 0) {
    std::fprintf(stderr, "[adv] frozen_destructor_without_reset FAILED (status=0x%x)\n", st);
    return 1;
  }
  std::printf("[adv] frozen_destructor_without_reset + ext_view.alloc_bytes==slice_bytes PASS\n");
  std::fflush(stdout);
  return 0;
}

int test_wrap_death_suite() {
  int fails = 0;
  fails += expect_sigabrt("wrap_cudaMalloc", trigger_wrap_cuda_malloc, "cudaMalloc");
  fails += expect_sigabrt("wrap_cudaMallocAsync", trigger_wrap_cuda_malloc_async,
                          "cudaMallocAsync");
  fails += expect_sigabrt("wrap_cudaFreeAsync", trigger_wrap_cuda_free_async, "cudaFreeAsync");
  fails += test_frozen_destructor_without_reset();
  fails += expect_sigabrt("wrap_cudaHostAlloc", trigger_wrap_cuda_host_alloc, "cudaHostAlloc");
  fails += expect_sigabrt("wrap_cuMemAlloc_v2", trigger_wrap_cu_mem_alloc_v2, "cuMemAlloc_v2");
  fails += expect_sigabrt("wrap_cuMemFree_v2", trigger_wrap_cu_mem_free_v2, "cuMemFree_v2");
  fails += expect_sigabrt("wrap_cuMemCreate", trigger_wrap_cu_mem_create, "cuMemCreate");
  fails += expect_sigabrt("wrap_cuMemAddressReserve", trigger_wrap_cu_mem_address_reserve,
                          "cuMemAddressReserve");
  fails += expect_sigabrt("wrap_cuMemUnmap", trigger_wrap_cu_mem_unmap, "cuMemUnmap");
  fails += expect_sigabrt("wrap_cudaMemcpy", trigger_wrap_cuda_memcpy, "cudaMemcpy");
  fails += expect_sigabrt("wrap_cudaMemcpyAsync_D2H", trigger_wrap_cuda_memcpy_async_d2h,
                          "cudaMemcpyAsync(D2H)");
  fails += expect_sigabrt("wrap_cudaMemcpy2DAsync_D2H", trigger_wrap_cuda_memcpy2d_async_d2h,
                          "cudaMemcpy2DAsync(D2H)");
  fails += expect_sigabrt("wrap_cudaMemset", trigger_wrap_cuda_memset, "cudaMemset");
  fails += expect_sigabrt("wrap_cudaMemset2D", trigger_wrap_cuda_memset2d, "cudaMemset2D");
  fails += expect_sigabrt("wrap_cudaMemset3D", trigger_wrap_cuda_memset3d, "cudaMemset3D");
  fails += expect_sigabrt("wrap_cudaStreamSynchronize", trigger_wrap_cuda_stream_sync,
                          "cudaStreamSynchronize");
  fails += expect_sigabrt("wrap_cudaEventSynchronize", trigger_wrap_cuda_event_sync,
                          "cudaEventSynchronize");
  fails += expect_sigabrt("wrap_cuStreamSynchronize", trigger_wrap_cu_stream_sync,
                          "cuStreamSynchronize");
  fails += expect_sigabrt("wrap_cuEventSynchronize", trigger_wrap_cu_event_sync,
                          "cuEventSynchronize");
  fails += expect_sigabrt("wrap_cuCtxSynchronize", trigger_wrap_cu_ctx_sync, "cuCtxSynchronize");
  fails += expect_sigabrt("wrap_socket", trigger_wrap_socket, "socket");
  fails += expect_sigabrt("wrap_pthread_create", trigger_wrap_pthread_create, "pthread_create");
  fails += expect_sigabrt("frozen_barrier", trigger_frozen_barrier,
                          "CommResources::barrier() called after freeze_runtime()");
  fails += expect_sigabrt("frozen_alloc_buffer", trigger_frozen_alloc_buffer,
                          "called after freeze()");
  fails += expect_sigabrt("frozen_register_buffer", trigger_frozen_register_buffer,
                          "called after freeze()");
  fails += expect_sigabrt("double_freeze", trigger_double_freeze, "already frozen");
  fails += expect_sigabrt("fault_register_oob_subslice", trigger_register_oob_subslice,
                          "exceeds base allocation size");
  fails += expect_sigabrt("fault_register_host_ptr", trigger_register_host_ptr,
                          "local_ptr must be device memory");
  fails += expect_sigabrt("fault_exceed_max_buffers", trigger_exceed_max_buffers,
                          "exceeded kMaxBuffers");
  return fails;
}

int test_fault_existing_file_preserved() {
  char tmpl[] = "/tmp/minicomm_adv_existing_XXXXXX";
  const int tmp_fd = ::mkstemp(tmpl);
  if (tmp_fd < 0) return 1;
  const ssize_t wr = ::write(tmp_fd, "KEEP", 4);
  ::close(tmp_fd);
  if (wr != 4) {
    ::unlink(tmpl);
    return 1;
  }
  const std::string path(tmpl);

  int err_pipe[2]{-1, -1};
  if (::pipe(err_pipe) != 0) {
    ::unlink(path.c_str());
    return 1;
  }
  const pid_t pid = ::fork();
  if (pid < 0) return 1;
  if (pid == 0) {
    ::close(err_pipe[0]);
    ::dup2(err_pipe[1], STDERR_FILENO);
    ::close(err_pipe[1]);
    minicomm::Bootstrap bs;
    bs.init(0, 2, path, 1500);
    _exit(0);
  }
  ::close(err_pipe[1]);
  int st = 0;
  const bool done = wait_pid_timeout(pid, 5000, &st);
  const std::string err = drain_fd(err_pipe[0]);

  char buf[8]{};
  FILE* f2 = std::fopen(path.c_str(), "rb");
  const bool preserved = (f2 != nullptr && std::fread(buf, 1, 4, f2) == 4 &&
                          std::memcmp(buf, "KEEP", 4) == 0);
  if (f2) std::fclose(f2);
  ::unlink(path.c_str());

  if (!done || !WIFSIGNALED(st) || WTERMSIG(st) != SIGABRT || !preserved ||
      err.find("bind() failed") == std::string::npos) {
    std::fprintf(stderr, "[adv] fault_existing_file_preserved FAILED (preserved=%d, stderr=%s)\n",
                 preserved ? 1 : 0, err.c_str());
    return 1;
  }
  std::printf("[adv] fault_existing_file_preserved PASS (SIGABRT, file intact)\n");
  std::fflush(stdout);
  return 0;
}

int run_2rank_init_abort(const char* name, int dev0, int dev1, std::size_t bytes0,
                         std::size_t bytes1, const char* expected_substr) {
  const std::string uds_path = "/tmp/minicomm_adv_" + std::string(name) + "_" +
                               std::to_string(static_cast<long>(::getpid())) + ".sock";
  pid_t pids[2]{};
  int pipes[2][2]{{-1, -1}, {-1, -1}};
  for (int r = 0; r < 2; ++r) {
    if (::pipe(pipes[r]) != 0) return 1;
    const pid_t pid = ::fork();
    if (pid < 0) return 1;
    if (pid == 0) {
      ::close(pipes[r][0]);
      ::dup2(pipes[r][1], STDERR_FILENO);
      ::close(pipes[r][1]);
      minicomm::ResourceConfig cfg{};
      cfg.rank = r;
      cfg.world_size = 2;
      cfg.device_id = (r == 0) ? dev0 : dev1;
      cfg.uds_path = uds_path;
      cfg.timeout_ms = 1500;
      minicomm::CommResources res;
      res.init(cfg);
      (void)res.alloc_buffer((r == 0) ? bytes0 : bytes1);
      _exit(0);
    }
    ::close(pipes[r][1]);
    pids[r] = pid;
  }

  int fails = 0;
  for (int r = 0; r < 2; ++r) {
    int st = 0;
    const bool done = wait_pid_timeout(pids[r], 5000, &st);
    const std::string err = drain_fd(pipes[r][0]);
    if (!done || !WIFSIGNALED(st) || WTERMSIG(st) != SIGABRT ||
        err.find(expected_substr) == std::string::npos) {
      std::fprintf(stderr, "[adv] %s rank %d expected SIGABRT+'%s', status=0x%x, stderr: %s\n",
                   name, r, expected_substr, st, err.c_str());
      ++fails;
    }
  }
  ::unlink(uds_path.c_str());
  if (fails == 0) {
    std::printf("[adv] %s PASS (both ranks SIGABRT, matched '%s')\n", name, expected_substr);
    std::fflush(stdout);
  }
  return fails;
}

int run_2rank_kind_mismatch_abort(const char* name, bool rank0_alloc_owned,
                                  const char* expected_substr) {
  const std::string uds_path = "/tmp/minicomm_adv_" + std::string(name) + "_" +
                               std::to_string(static_cast<long>(::getpid())) + ".sock";
  pid_t pids[2]{};
  int pipes[2][2]{{-1, -1}, {-1, -1}};
  for (int r = 0; r < 2; ++r) {
    if (::pipe(pipes[r]) != 0) return 1;
    const pid_t pid = ::fork();
    if (pid < 0) return 1;
    if (pid == 0) {
      ::close(pipes[r][0]);
      ::dup2(pipes[r][1], STDERR_FILENO);
      ::close(pipes[r][1]);
      minicomm::ResourceConfig cfg{};
      cfg.rank = r;
      cfg.world_size = 2;
      cfg.device_id = r;
      cfg.uds_path = uds_path;
      cfg.timeout_ms = 2500;
      minicomm::CommResources res;
      res.init(cfg);
      if (r == 0) {
        if (rank0_alloc_owned) {
          (void)res.alloc_buffer(kRegionBytes);
        } else {
          ExtVmmAlloc vmm = create_ext_vmm(0, kRegionBytes);
          (void)res.register_buffer(reinterpret_cast<void*>(vmm.va), kRegionBytes);
        }
      } else {
        void* p = nullptr;
        if (cudaMalloc(&p, kRegionBytes) != cudaSuccess) _exit(99);
        (void)res.register_buffer(p, kRegionBytes);
      }
      _exit(0);
    }
    ::close(pipes[r][1]);
    pids[r] = pid;
  }

  int fails = 0;
  for (int r = 0; r < 2; ++r) {
    int st = 0;
    const bool done = wait_pid_timeout(pids[r], 5000, &st);
    const std::string err = drain_fd(pipes[r][0]);
    if (!done || !WIFSIGNALED(st) || WTERMSIG(st) != SIGABRT ||
        err.find(expected_substr) == std::string::npos) {
      std::fprintf(stderr, "[adv] %s rank %d expected SIGABRT+'%s', status=0x%x, stderr: %s\n",
                   name, r, expected_substr, st, err.c_str());
      ++fails;
    }
  }
  ::unlink(uds_path.c_str());
  if (fails == 0) {
    std::printf("[adv] %s PASS (both ranks SIGABRT, matched '%s')\n", name, expected_substr);
    std::fflush(stdout);
  }
  return fails;
}

int test_fault_peer_early_crash() {
  int fails = 0;
  const std::string base =
      "/tmp/minicomm_adv_crash_" + std::to_string(static_cast<long>(::getpid()));

  for (int mode = 0; mode < 2; ++mode) {
    const std::string uds_path = base + "_" + std::to_string(mode) + ".sock";
    int p0_err[2]{-1, -1};
    if (::pipe(p0_err) != 0) return 1;
    const pid_t p0 = ::fork();
    if (p0 < 0) return 1;
    if (p0 == 0) {
      ::close(p0_err[0]);
      ::dup2(p0_err[1], STDERR_FILENO);
      ::close(p0_err[1]);
      if (mode == 0) {
        minicomm::ResourceConfig cfg{0, 2, 0, uds_path, 1500};
        minicomm::CommResources res;
        res.init(cfg);
      } else {
        minicomm::Bootstrap bs;
        bs.init(0, 2, uds_path, 1500);
        bs.barrier();
      }
      _exit(0);
    }
    ::close(p0_err[1]);
    const pid_t p1 = ::fork();
    if (p1 < 0) return 1;
    if (p1 == 0) {
      if (mode == 1) {
        minicomm::Bootstrap bs;
        bs.init(1, 2, uds_path, 1500);
      }
      _exit(1);
    }
    int st1 = 0, st0 = 0;
    (void)wait_pid_timeout(p1, 5000, &st1);
    const bool done = wait_pid_timeout(p0, 5000, &st0);
    const std::string err = drain_fd(p0_err[0]);
    const bool matched = (mode == 0)
                             ? (err.find("timed out") != std::string::npos)
                             : (err.find("EOF") != std::string::npos ||
                                err.find("POLLHUP") != std::string::npos);
    if (!done || !WIFSIGNALED(st0) || WTERMSIG(st0) != SIGABRT || !matched) {
      std::fprintf(stderr, "[adv] fault_peer_crash(mode=%d) status=0x%x stderr: %s\n", mode, st0,
                   err.c_str());
      ++fails;
    }
    ::unlink(uds_path.c_str());
  }

  if (fails == 0) {
    std::printf("[adv] fault_peer_early_crash (pre-handshake + pre-barrier) PASS (SIGABRT < 5s)\n");
    std::fflush(stdout);
  }
  return fails;
}

}  // namespace

int main(int argc, char** argv) {
  int world_size = 2;
  bool run_abort_tests = true;
  for (int i = 1; i < argc; ++i) {
    if (std::strcmp(argv[i], "--no-abort-tests") == 0) {
      run_abort_tests = false;
    } else {
      world_size = std::atoi(argv[i]);
    }
  }
  if (world_size < 1 || world_size > minicomm::kMaxRanks) {
    std::fprintf(stderr, "Invalid world_size=%d\n", world_size);
    return 1;
  }

  int fails = 0;

  if (run_abort_tests) {
    fails += test_wrap_death_suite();
  }

  // Always verify 1-rank mixed all-pairs + canary + freeze + post-destroy survival,
  // plus requested world_size if > 1.
  fails += test_mixed_all_pairs(1);
  if (world_size > 1) {
    fails += test_mixed_all_pairs(world_size);
  }

  // Mixed-mode zero-leak 30-cycle lifecycle test (VRAM + /proc/self/fd).
  fails += test_zero_leak_lifecycle(world_size >= 2 ? 2 : 1);

  if (run_abort_tests) {
    fails += run_2rank_init_abort("fault_duplicate_uuid", 0, 0, 4096, 4096, "duplicate GPU UUID");
    if (world_size >= 2) {
      fails +=
          run_2rank_init_abort("fault_mismatched_data_bytes", 0, 1, 4096, 8192,
                               "buffer size mismatch");
      fails += run_2rank_kind_mismatch_abort("fault_kind_mismatch_extvmm_vs_extmalloc", false,
                                             "buffer kind, size, or bounds mismatch");
      fails += run_2rank_kind_mismatch_abort("fault_kind_mismatch_alloc_vs_register", true,
                                             "buffer kind");
    }
    fails += test_fault_peer_early_crash();
    fails += test_fault_existing_file_preserved();
  }

  return fails == 0 ? 0 : 1;
}
