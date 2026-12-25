#include "minicomm/resources.hpp"

#include <cuda_runtime.h>
#include <sys/wait.h>
#include <unistd.h>

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <string>

namespace {

constexpr int kNumElems = 1024;

__global__ void p2p_write_kernel(minicomm::PeerTable pt) {
  const int tid = blockIdx.x * blockDim.x + threadIdx.x;
  const int next = (pt.rank + 1) % pt.world_size;
  if (tid < kNumElems) {
    auto* dst = static_cast<std::uint32_t*>(pt.data[next]);
    dst[tid] = 0xA1000000u | (static_cast<std::uint32_t>(pt.rank) << 16) |
               static_cast<std::uint32_t>(tid);
  }
  if (tid == 0) {
    auto* ctrl = static_cast<std::uint32_t*>(pt.ctrl[next]);
    ctrl[0] = 0xC0DE0000u | static_cast<std::uint32_t>(pt.rank);
  }
}

__global__ void p2p_verify_kernel(minicomm::PeerTable pt, int* out_errors) {
  const int tid = blockIdx.x * blockDim.x + threadIdx.x;
  const int prev = (pt.rank + pt.world_size - 1) % pt.world_size;
  if (tid < kNumElems) {
    const auto* src = static_cast<const std::uint32_t*>(pt.data[pt.rank]);
    const std::uint32_t expected = 0xA1000000u | (static_cast<std::uint32_t>(prev) << 16) |
                                   static_cast<std::uint32_t>(tid);
    if (src[tid] != expected) atomicAdd(out_errors, 1);
  }
  if (tid == 0) {
    const auto* ctrl = static_cast<const std::uint32_t*>(pt.ctrl[pt.rank]);
    const std::uint32_t expected_ctrl = 0xC0DE0000u | static_cast<std::uint32_t>(prev);
    if (ctrl[0] != expected_ctrl) atomicAdd(out_errors, 1);
  }
}

void run_rank(int rank, int world_size, const std::string& uds_path) {
  minicomm::ResourceConfig cfg{};
  cfg.rank = rank;
  cfg.world_size = world_size;
  cfg.device_id = rank;
  cfg.data_bytes = kNumElems * sizeof(std::uint32_t);
  cfg.ctrl_bytes = 256;
  cfg.uds_path = uds_path;
  cfg.timeout_ms = 10000;

  minicomm::CommResources res;
  res.init(cfg);

  const minicomm::PeerTable pt = res.view();
  if (pt.rank != rank || pt.world_size != world_size || pt.device_id != rank) {
    std::fprintf(stderr, "rank %d: PeerTable metadata mismatch\n", rank);
    std::exit(1);
  }
  if (pt.data_alloc_bytes < cfg.data_bytes || pt.ctrl_alloc_bytes < cfg.ctrl_bytes) {
    std::fprintf(stderr, "rank %d: alloc_bytes smaller than requested\n", rank);
    std::exit(1);
  }
  for (int r = 0; r < world_size; ++r) {
    if (pt.data[r] == nullptr || pt.ctrl[r] == nullptr) {
      std::fprintf(stderr, "rank %d: null peer pointer for rank %d\n", rank, r);
      std::exit(1);
    }
  }

  const minicomm::WrapStats stats = minicomm::wrap_stats();
  if (stats.cu_mem_create_calls < 2 ||
      stats.cu_mem_map_calls < static_cast<std::uint64_t>(2 * world_size)) {
    std::fprintf(stderr, "rank %d: wrap_hooks did not observe expected VMM calls\n", rank);
    std::exit(1);
  }

  cudaStream_t stream = nullptr;
  if (cudaStreamCreate(&stream) != cudaSuccess) std::exit(2);

  int* d_errors = nullptr;
  if (cudaMalloc(&d_errors, sizeof(int)) != cudaSuccess) std::exit(2);
  if (cudaMemsetAsync(d_errors, 0, sizeof(int), stream) != cudaSuccess) std::exit(2);
  if (cudaStreamSynchronize(stream) != cudaSuccess) std::exit(2);

  // Freeze runtime and launch P2P write kernel by value (must not trigger any wrapped call).
  minicomm::freeze_runtime();
  p2p_write_kernel<<<(kNumElems + 255) / 256, 256, 0, stream>>>(pt);
  if (cudaGetLastError() != cudaSuccess) std::exit(3);
  minicomm::reset_runtime_freeze_for_test();

  if (cudaStreamSynchronize(stream) != cudaSuccess) std::exit(4);
  res.barrier();

  p2p_verify_kernel<<<(kNumElems + 255) / 256, 256, 0, stream>>>(pt, d_errors);
  if (cudaGetLastError() != cudaSuccess) std::exit(5);
  if (cudaStreamSynchronize(stream) != cudaSuccess) std::exit(5);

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

  std::printf("[smoke] rank %d/%d PASS (data_alloc=%zu, ctrl_alloc=%zu, cuMemCreate=%llu, cuMemMap=%llu)\n",
              rank, world_size, pt.data_alloc_bytes, pt.ctrl_alloc_bytes,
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

  pid_t pids[minicomm::kMaxRanks]{};
  for (int r = 0; r < world_size; ++r) {
    const pid_t pid = ::fork();
    if (pid < 0) {
      std::perror("fork");
      return 1;
    }
    if (pid == 0) {
      run_rank(r, world_size, uds_path);
    }
    pids[r] = pid;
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
