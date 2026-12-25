#include "minicomm/resources.hpp"

#include <cuda.h>
#include <cuda_runtime.h>
#include <sys/wait.h>
#include <unistd.h>

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <string>

namespace {

constexpr int kNumElems = 1024;
constexpr std::size_t kBufBytes = kNumElems * sizeof(std::uint32_t);
constexpr std::size_t kExtSliceOffset = 4096;

__global__ void p2p_write_kernel(minicomm::PeerBufferView owned_v,
                                 minicomm::PeerBufferView ext_ipc_v,
                                 minicomm::PeerBufferView ext_vmm_v) {
  const int tid = blockIdx.x * blockDim.x + threadIdx.x;
  const int next = (owned_v.rank + 1) % owned_v.world_size;
  if (tid < kNumElems) {
    const std::uint32_t base = (static_cast<std::uint32_t>(owned_v.rank) << 16) |
                               static_cast<std::uint32_t>(tid);
    static_cast<std::uint32_t*>(owned_v.ptrs[next])[tid] = 0xA1000000u | base;
    static_cast<std::uint32_t*>(ext_ipc_v.ptrs[next])[tid] = 0xB2000000u | base;
    static_cast<std::uint32_t*>(ext_vmm_v.ptrs[next])[tid] = 0xC3000000u | base;
  }
}

__global__ void p2p_verify_kernel(minicomm::PeerBufferView owned_v,
                                  minicomm::PeerBufferView ext_ipc_v,
                                  minicomm::PeerBufferView ext_vmm_v, int* out_errors) {
  const int tid = blockIdx.x * blockDim.x + threadIdx.x;
  const int prev = (owned_v.rank + owned_v.world_size - 1) % owned_v.world_size;
  if (tid < kNumElems) {
    const std::uint32_t base = (static_cast<std::uint32_t>(prev) << 16) |
                               static_cast<std::uint32_t>(tid);
    if (static_cast<const std::uint32_t*>(owned_v.ptrs[owned_v.rank])[tid] != (0xA1000000u | base)) {
      atomicAdd(out_errors, 1);
    }
    if (static_cast<const std::uint32_t*>(ext_ipc_v.ptrs[ext_ipc_v.rank])[tid] !=
        (0xB2000000u | base)) {
      atomicAdd(out_errors, 1);
    }
    if (static_cast<const std::uint32_t*>(ext_vmm_v.ptrs[ext_vmm_v.rank])[tid] !=
        (0xC3000000u | base)) {
      atomicAdd(out_errors, 1);
    }
  }
}

void alloc_ext_vmm(int device_id, std::size_t* out_size, CUmemGenericAllocationHandle* out_h,
                   CUdeviceptr* out_va) {
  CUmemAllocationProp prop{};
  prop.type = CU_MEM_ALLOCATION_TYPE_PINNED;
  prop.location.type = CU_MEM_LOCATION_TYPE_DEVICE;
  prop.location.id = device_id;
  prop.requestedHandleTypes = CU_MEM_HANDLE_TYPE_POSIX_FILE_DESCRIPTOR;
  std::size_t gran = 0;
  if (cuMemGetAllocationGranularity(&gran, &prop, CU_MEM_ALLOC_GRANULARITY_MINIMUM) != CUDA_SUCCESS) {
    std::exit(20);
  }
  *out_size = gran;
  if (cuMemCreate(out_h, gran, &prop, 0) != CUDA_SUCCESS ||
      cuMemAddressReserve(out_va, gran, gran, 0, 0) != CUDA_SUCCESS ||
      cuMemMap(*out_va, gran, 0, *out_h, 0) != CUDA_SUCCESS) {
    std::exit(21);
  }
  CUmemAccessDesc access{};
  access.location.type = CU_MEM_LOCATION_TYPE_DEVICE;
  access.location.id = device_id;
  access.flags = CU_MEM_ACCESS_FLAGS_PROT_READWRITE;
  if (cuMemSetAccess(*out_va, gran, &access, 1) != CUDA_SUCCESS) std::exit(22);
}

void run_rank(int rank, int world_size, const std::string& uds_path, int ready_wr, int go_rd) {
  minicomm::ResourceConfig cfg{};
  cfg.rank = rank;
  cfg.world_size = world_size;
  cfg.device_id = rank;
  cfg.uds_path = uds_path;
  cfg.timeout_ms = 10000;

  minicomm::CommResources res;
  res.init(cfg);

  // 1. Owned VMM buffer
  const int owned_id = res.alloc_buffer(kBufBytes);

  // 2. External cudaMalloc buffer (registered at non-zero sub-slice offset)
  void* ext_ipc_raw = nullptr;
  if (cudaMalloc(&ext_ipc_raw, kExtSliceOffset + kBufBytes) != cudaSuccess) std::exit(2);
  if (cudaMemset(ext_ipc_raw, 0, kExtSliceOffset + kBufBytes) != cudaSuccess) std::exit(2);
  void* ext_ipc_slice = static_cast<std::uint8_t*>(ext_ipc_raw) + kExtSliceOffset;
  const int ext_ipc_id = res.register_buffer(ext_ipc_slice, kBufBytes);

  // 3. External VMM buffer (registered at non-zero sub-slice offset)
  std::size_t ext_vmm_size = 0;
  CUmemGenericAllocationHandle ext_vmm_h = 0;
  CUdeviceptr ext_vmm_va = 0;
  alloc_ext_vmm(rank, &ext_vmm_size, &ext_vmm_h, &ext_vmm_va);
  if (cudaMemset(reinterpret_cast<void*>(ext_vmm_va), 0, ext_vmm_size) != cudaSuccess) std::exit(2);
  void* ext_vmm_slice = reinterpret_cast<std::uint8_t*>(ext_vmm_va) + kExtSliceOffset;
  const int ext_vmm_id = res.register_buffer(ext_vmm_slice, kBufBytes);

  const minicomm::PeerBufferView owned_v = res.buffer_view(owned_id);
  const minicomm::PeerBufferView ext_ipc_v = res.buffer_view(ext_ipc_id);
  const minicomm::PeerBufferView ext_vmm_v = res.buffer_view(ext_vmm_id);

  if (owned_v.rank != rank || owned_v.world_size != world_size || owned_v.bytes != kBufBytes ||
      owned_v.alloc_bytes < kBufBytes || ext_ipc_v.ptrs[rank] != ext_ipc_slice ||
      ext_vmm_v.ptrs[rank] != ext_vmm_slice || res.num_buffers() != 3) {
    std::fprintf(stderr, "rank %d: PeerBufferView metadata mismatch\n", rank);
    std::exit(1);
  }
  for (int r = 0; r < world_size; ++r) {
    if (!owned_v.ptrs[r] || !ext_ipc_v.ptrs[r] || !ext_vmm_v.ptrs[r]) {
      std::fprintf(stderr, "rank %d: null peer pointer for rank %d\n", rank, r);
      std::exit(1);
    }
  }

  cudaStream_t stream = nullptr;
  int* d_errors = nullptr;
  if (cudaStreamCreate(&stream) != cudaSuccess ||
      cudaMalloc(&d_errors, sizeof(int)) != cudaSuccess ||
      cudaMemsetAsync(d_errors, 0, sizeof(int), stream) != cudaSuccess ||
      cudaStreamSynchronize(stream) != cudaSuccess) {
    std::exit(2);
  }

  // Strict post-build freeze: barrier + freeze_runtime().
  res.freeze();
  if (!res.is_frozen() || !minicomm::is_runtime_frozen()) std::exit(3);

  // Hot-path P2P write across all 3 unified buffer views while frozen.
  p2p_write_kernel<<<(kNumElems + 255) / 256, 256, 0, stream>>>(owned_v, ext_ipc_v, ext_vmm_v);
  if (cudaGetLastError() != cudaSuccess) std::exit(3);

  // Unfreeze only for test verification & teardown.
  minicomm::reset_runtime_freeze_for_test();
  if (cudaStreamSynchronize(stream) != cudaSuccess) std::exit(4);

  // Parent-coordinated pipe barrier so all ranks finish writes before verify.
  char tok = 1;
  if (::write(ready_wr, &tok, 1) != 1 || ::read(go_rd, &tok, 1) != 1) std::exit(4);
  ::close(ready_wr);
  ::close(go_rd);

  p2p_verify_kernel<<<(kNumElems + 255) / 256, 256, 0, stream>>>(owned_v, ext_ipc_v, ext_vmm_v,
                                                                 d_errors);
  if (cudaGetLastError() != cudaSuccess || cudaStreamSynchronize(stream) != cudaSuccess) {
    std::exit(5);
  }

  int h_errors = -1;
  if (cudaMemcpy(&h_errors, d_errors, sizeof(int), cudaMemcpyDeviceToHost) != cudaSuccess) {
    std::exit(6);
  }
  if (h_errors != 0) {
    std::fprintf(stderr, "rank %d: P2P verification failed with %d errors\n", rank, h_errors);
    std::exit(7);
  }

  cudaFree(d_errors);
  cudaStreamDestroy(stream);
  res.destroy();

  // Verify user-owned external buffers remain valid & intact after res.destroy().
  std::uint32_t h_ipc[4]{};
  std::uint32_t h_vmm[4]{};
  if (cudaMemcpy(h_ipc, ext_ipc_slice, sizeof(h_ipc), cudaMemcpyDeviceToHost) != cudaSuccess ||
      cudaMemcpy(h_vmm, ext_vmm_slice, sizeof(h_vmm), cudaMemcpyDeviceToHost) != cudaSuccess) {
    std::fprintf(stderr, "rank %d: external buffer invalid after res.destroy()\n", rank);
    std::exit(8);
  }
  const int prev = (rank + world_size - 1) % world_size;
  if (h_ipc[0] != (0xB2000000u | (static_cast<std::uint32_t>(prev) << 16)) ||
      h_vmm[0] != (0xC3000000u | (static_cast<std::uint32_t>(prev) << 16))) {
    std::fprintf(stderr, "rank %d: external buffer contents corrupted after res.destroy()\n", rank);
    std::exit(9);
  }

  cudaFree(ext_ipc_raw);
  cuMemUnmap(ext_vmm_va, ext_vmm_size);
  cuMemAddressFree(ext_vmm_va, ext_vmm_size);
  cuMemRelease(ext_vmm_h);

  const minicomm::WrapStats stats = minicomm::wrap_stats();
  std::printf("[smoke] rank %d/%d PASS (owned+ext_ipc+ext_vmm, owned_alloc=%zu, "
              "cuMemCreate=%llu, cuMemMap=%llu)\n",
              rank, world_size, owned_v.alloc_bytes,
              static_cast<unsigned long long>(stats.cu_mem_create_calls),
              static_cast<unsigned long long>(stats.cu_mem_map_calls));
  std::fflush(stdout);
  std::exit(0);
}

}  // namespace

int main(int argc, char** argv) {
  int world_size = 2;
  if (argc > 1) world_size = std::atoi(argv[1]);
  if (world_size < 1 || world_size > minicomm::kMaxRanks) {
    std::fprintf(stderr, "Invalid world_size=%d\n", world_size);
    return 1;
  }

  const std::string uds_path =
      "/tmp/minicomm_smoke_" + std::to_string(static_cast<long>(::getpid())) + ".sock";

  int ready_pipes[minicomm::kMaxRanks][2]{};
  int go_pipes[minicomm::kMaxRanks][2]{};
  for (int r = 0; r < world_size; ++r) {
    if (::pipe(ready_pipes[r]) != 0 || ::pipe(go_pipes[r]) != 0) return 1;
  }

  pid_t pids[minicomm::kMaxRanks]{};
  for (int r = 0; r < world_size; ++r) {
    const pid_t pid = ::fork();
    if (pid < 0) {
      std::perror("fork");
      return 1;
    }
    if (pid == 0) {
      for (int i = 0; i < world_size; ++i) {
        ::close(ready_pipes[i][0]);
        ::close(go_pipes[i][1]);
        if (i != r) {
          ::close(ready_pipes[i][1]);
          ::close(go_pipes[i][0]);
        }
      }
      run_rank(r, world_size, uds_path, ready_pipes[r][1], go_pipes[r][0]);
    }
    pids[r] = pid;
    ::close(ready_pipes[r][1]);
    ::close(go_pipes[r][0]);
  }

  for (int r = 0; r < world_size; ++r) {
    char tok = 0;
    const ssize_t n = ::read(ready_pipes[r][0], &tok, 1);
    ::close(ready_pipes[r][0]);
    if (n != 1) std::fprintf(stderr, "[smoke] parent read from rank %d failed\n", r);
  }
  for (int r = 0; r < world_size; ++r) {
    char tok = 1;
    const ssize_t n = ::write(go_pipes[r][1], &tok, 1);
    ::close(go_pipes[r][1]);
    if (n != 1) std::fprintf(stderr, "[smoke] parent write to rank %d failed\n", r);
  }

  int failures = 0;
  for (int r = 0; r < world_size; ++r) {
    int status = 0;
    if (::waitpid(pids[r], &status, 0) < 0 || !WIFEXITED(status) || WEXITSTATUS(status) != 0) {
      std::fprintf(stderr, "[smoke] rank %d failed (status=0x%x)\n", r, status);
      ++failures;
    }
  }

  if (world_size > 1 && ::access(uds_path.c_str(), F_OK) == 0) {
    std::fprintf(stderr, "[smoke] UDS socket %s was not unlinked on teardown\n", uds_path.c_str());
    ++failures;
  }

  return failures == 0 ? 0 : 1;
}
