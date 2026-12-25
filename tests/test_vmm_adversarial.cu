#include "minicomm/resources.hpp"

#include <cuda.h>
#include <cuda_runtime.h>
#include <dirent.h>
#include <poll.h>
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

__host__ __device__ inline std::uint32_t pattern_word(int src, int dst, std::uint32_t word_idx,
                                                      int is_ctrl) {
  const std::uint32_t tag = is_ctrl ? 0xC7000000u : 0xD4000000u;
  const std::uint32_t v = tag | (static_cast<std::uint32_t>(src & 0xF) << 20) |
                          (static_cast<std::uint32_t>(dst & 0xF) << 16) |
                          ((word_idx * 2654435761u) & 0xFFFFu);
  return v == 0xA5A5A5A5u ? (v ^ 0x1u) : v;
}

__global__ void all_pairs_write_kernel(minicomm::PeerTable pt) {
  const std::uint32_t tid = blockIdx.x * blockDim.x + threadIdx.x;
  constexpr std::uint32_t kChunkWords = static_cast<std::uint32_t>(kChunkBytes / sizeof(std::uint32_t));
  if (tid >= kChunkWords) return;

  const int src = pt.rank;
  const std::size_t byte_off = static_cast<std::size_t>(src) * kSlotStride + kGuardBytes;
  for (int dst = 0; dst < pt.world_size; ++dst) {
    if (pt.world_size > 1 && dst == src) continue;
    auto* data_dst = reinterpret_cast<std::uint32_t*>(
        static_cast<std::uint8_t*>(pt.data[dst]) + byte_off);
    auto* ctrl_dst = reinterpret_cast<std::uint32_t*>(
        static_cast<std::uint8_t*>(pt.ctrl[dst]) + byte_off);
    data_dst[tid] = pattern_word(src, dst, tid, 0);
    ctrl_dst[tid] = pattern_word(src, dst, tid, 1);
  }
}

__device__ void verify_region(const std::uint8_t* base, std::size_t alloc_bytes, int my_rank,
                              int world_size, int is_ctrl, int* out_errors) {
  const std::size_t tid = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  const std::size_t stride = static_cast<std::size_t>(gridDim.x) * blockDim.x;
  const std::size_t total_words = alloc_bytes / sizeof(std::uint32_t);
  const auto* words = reinterpret_cast<const std::uint32_t*>(base);

  for (std::size_t w = tid; w < total_words; w += stride) {
    const std::size_t byte_pos = w * sizeof(std::uint32_t);
    std::uint32_t expected = 0xA5A5A5A5u;
    if (byte_pos < kRegionBytes) {
      const int slot = static_cast<int>(byte_pos / kSlotStride);
      const std::size_t in_slot = byte_pos % kSlotStride;
      const bool active_slot = (world_size == 1) ? (slot == 0) : (slot < world_size && slot != my_rank);
      if (active_slot && in_slot >= kGuardBytes && in_slot < kGuardBytes + kChunkBytes) {
        const std::uint32_t word_idx =
            static_cast<std::uint32_t>((in_slot - kGuardBytes) / sizeof(std::uint32_t));
        expected = pattern_word(slot, my_rank, word_idx, is_ctrl);
      }
    }
    if (words[w] != expected) {
      atomicAdd(out_errors, 1);
    }
  }
}

__global__ void all_pairs_verify_kernel(minicomm::PeerTable pt, int* out_errors) {
  verify_region(static_cast<const std::uint8_t*>(pt.data[pt.rank]), pt.data_alloc_bytes, pt.rank,
                pt.world_size, 0, out_errors);
  verify_region(static_cast<const std::uint8_t*>(pt.ctrl[pt.rank]), pt.ctrl_alloc_bytes, pt.rank,
                pt.world_size, 1, out_errors);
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

void run_all_pairs_once(minicomm::CommResources& res, cudaStream_t stream, int* d_errors,
                        bool check_freeze) {
  const minicomm::PeerTable pt = res.view();
  if (cudaMemsetAsync(pt.data[pt.rank], kCanaryByte, pt.data_alloc_bytes, stream) != cudaSuccess ||
      cudaMemsetAsync(pt.ctrl[pt.rank], kCanaryByte, pt.ctrl_alloc_bytes, stream) != cudaSuccess ||
      cudaMemsetAsync(d_errors, 0, sizeof(int), stream) != cudaSuccess ||
      cudaStreamSynchronize(stream) != cudaSuccess) {
    std::fprintf(stderr, "rank %d: pre-poison failed\n", pt.rank);
    std::exit(10);
  }

  res.barrier();

  const minicomm::WrapStats before = minicomm::wrap_stats();
  if (check_freeze) {
    minicomm::freeze_runtime();
    if (!minicomm::is_runtime_frozen()) std::exit(12);
  }
  all_pairs_write_kernel<<<4, 256, 0, stream>>>(pt);
  const cudaError_t launch_err = cudaGetLastError();
  const minicomm::WrapStats after = minicomm::wrap_stats();
  if (check_freeze) minicomm::reset_runtime_freeze_for_test();

  if (launch_err != cudaSuccess) {
    std::fprintf(stderr, "rank %d: write kernel launch failed: %s\n",
                 pt.rank, cudaGetErrorString(launch_err));
    std::exit(11);
  }
  if (check_freeze && std::memcmp(&before, &after, sizeof(before)) != 0) {
    std::fprintf(stderr, "rank %d: wrap_stats changed during frozen kernel launch\n", pt.rank);
    std::exit(12);
  }

  if (cudaStreamSynchronize(stream) != cudaSuccess) std::exit(13);
  res.barrier();

  all_pairs_verify_kernel<<<128, 256, 0, stream>>>(pt, d_errors);
  if (cudaGetLastError() != cudaSuccess || cudaStreamSynchronize(stream) != cudaSuccess) {
    std::exit(14);
  }

  int h_errors = -1;
  if (cudaMemcpy(&h_errors, d_errors, sizeof(int), cudaMemcpyDeviceToHost) != cudaSuccess) {
    std::exit(15);
  }
  if (h_errors != 0) {
    std::fprintf(stderr, "rank %d/%d: all-pairs + canary verify FAILED with %d errors\n",
                 pt.rank, pt.world_size, h_errors);
    std::exit(16);
  }
}

int test_all_pairs(int world_size) {
  const std::string uds_path =
      "/tmp/minicomm_adv_pairs_" + std::to_string(static_cast<long>(::getpid())) +
      "_w" + std::to_string(world_size) + ".sock";

  pid_t pids[minicomm::kMaxRanks]{};
  for (int r = 0; r < world_size; ++r) {
    const pid_t pid = ::fork();
    if (pid < 0) return 1;
    if (pid == 0) {
      minicomm::ResourceConfig cfg{};
      cfg.rank = r;
      cfg.world_size = world_size;
      cfg.device_id = r;
      cfg.data_bytes = kRegionBytes;
      cfg.ctrl_bytes = kRegionBytes;
      cfg.uds_path = uds_path;
      cfg.timeout_ms = 10000;

      minicomm::CommResources res;
      res.init(cfg);

      cudaStream_t stream = nullptr;
      int* d_errors = nullptr;
      if (cudaStreamCreate(&stream) != cudaSuccess ||
          cudaMalloc(&d_errors, sizeof(int)) != cudaSuccess) {
        std::exit(9);
      }

      run_all_pairs_once(res, stream, d_errors, /*check_freeze=*/true);

      cudaFree(d_errors);
      cudaStreamDestroy(stream);
      res.destroy();
      std::exit(0);
    }
    pids[r] = pid;
  }

  int fails = 0;
  for (int r = 0; r < world_size; ++r) {
    int st = 0;
    if (!wait_pid_timeout(pids[r], 30000, &st) || !WIFEXITED(st) || WEXITSTATUS(st) != 0) {
      std::fprintf(stderr, "[adv] all_pairs(W=%d) rank %d failed (status=0x%x)\n",
                   world_size, r, st);
      ++fails;
    }
  }
  if (world_size > 1 && ::access(uds_path.c_str(), F_OK) == 0) {
    std::fprintf(stderr, "[adv] all_pairs(W=%d) leaked UDS path %s\n", world_size, uds_path.c_str());
    ::unlink(uds_path.c_str());
    ++fails;
  }
  if (fails == 0) {
    std::printf("[adv] all_pairs + 0xA5 canary + frozen wrap_stats (+0) W=%d PASS (%d edges)\n",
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
        minicomm::ResourceConfig cfg{};
        cfg.rank = r;
        cfg.world_size = world_size;
        cfg.device_id = r;
        cfg.data_bytes = kRegionBytes;
        cfg.ctrl_bytes = kRegionBytes;
        cfg.uds_path = base_uds + "_c" + std::to_string(cycle_idx) + ".sock";
        cfg.timeout_ms = 10000;

        minicomm::CommResources res;
        res.init(cfg);
        run_all_pairs_once(res, stream, d_errors, /*check_freeze=*/false);
        res.destroy();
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
                     "[adv] leak rank %d: vram_delta=%lld bytes (base=%zu after=%zu), "
                     "fd_delta=%d (base=%d after=%d)\n",
                     r, vram_delta, free_base, free_after, fd_delta, fd_base, fd_after);
        std::exit(25);
      }

      cudaFree(d_errors);
      cudaStreamDestroy(stream);
      if (r == 0) {
        std::printf("[adv] zero_leak_lifecycle W=%d cycles=%d PASS (vram_delta=0B, fd_delta=0)\n",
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
      std::fprintf(stderr, "[adv] zero_leak_lifecycle rank %d failed (status=0x%x)\n", r, st);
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
    std::fprintf(stderr, "[adv] death test '%s' missing '%s' in stderr: %s\n",
                 name, expected_substr, err.c_str());
    return 1;
  }
  std::printf("[adv] death test '%s' PASS (SIGABRT, matched '%s')\n", name, expected_substr);
  std::fflush(stdout);
  return 0;
}

void trigger_wrap_cuda_malloc() {
  minicomm::freeze_runtime();
  void* p = nullptr;
  (void)cudaMalloc(&p, 64);
}

void trigger_wrap_cu_mem_create() {
  minicomm::freeze_runtime();
  CUmemGenericAllocationHandle h = 0;
  CUmemAllocationProp prop{};
  (void)cuMemCreate(&h, 2u << 20, &prop, 0);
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

void trigger_wrap_cuda_stream_sync() {
  minicomm::freeze_runtime();
  (void)cudaStreamSynchronize(nullptr);
}

void trigger_wrap_cuda_event_sync() {
  minicomm::freeze_runtime();
  (void)cudaEventSynchronize(nullptr);
}

void trigger_wrap_socket() {
  minicomm::freeze_runtime();
  (void)::socket(AF_UNIX, SOCK_STREAM, 0);
}

void trigger_frozen_barrier() {
  minicomm::ResourceConfig cfg{0, 1, 0, 4096, 4096, "", 1500};
  minicomm::CommResources res;
  res.init(cfg);
  minicomm::freeze_runtime();
  res.barrier();
}

int test_wrap_death_suite() {
  int fails = 0;
  fails += expect_sigabrt("wrap_cudaMalloc", trigger_wrap_cuda_malloc, "cudaMalloc");
  fails += expect_sigabrt("wrap_cuMemCreate", trigger_wrap_cu_mem_create, "cuMemCreate");
  fails += expect_sigabrt("wrap_cudaMemcpy", trigger_wrap_cuda_memcpy, "cudaMemcpy");
  fails += expect_sigabrt("wrap_cudaMemcpyAsync_D2H", trigger_wrap_cuda_memcpy_async_d2h,
                          "cudaMemcpyAsync(D2H)");
  fails += expect_sigabrt("wrap_cudaMemcpy2DAsync_D2H", trigger_wrap_cuda_memcpy2d_async_d2h,
                          "cudaMemcpy2DAsync(D2H)");
  fails += expect_sigabrt("wrap_cudaMemset", trigger_wrap_cuda_memset, "cudaMemset");
  fails += expect_sigabrt("wrap_cudaStreamSynchronize", trigger_wrap_cuda_stream_sync,
                          "cudaStreamSynchronize");
  fails += expect_sigabrt("wrap_cudaEventSynchronize", trigger_wrap_cuda_event_sync,
                          "cudaEventSynchronize");
  fails += expect_sigabrt("wrap_socket", trigger_wrap_socket, "socket");
  fails += expect_sigabrt("frozen_barrier", trigger_frozen_barrier,
                          "CommResources::barrier() called after freeze_runtime()");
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
      cfg.data_bytes = (r == 0) ? bytes0 : bytes1;
      cfg.ctrl_bytes = 4096;
      cfg.uds_path = uds_path;
      cfg.timeout_ms = 1500;
      minicomm::CommResources res;
      res.init(cfg);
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
        minicomm::ResourceConfig cfg{0, 2, 0, 4096, 4096, uds_path, 1500};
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
      std::fprintf(stderr, "[adv] fault_peer_crash(mode=%d) status=0x%x stderr: %s\n",
                   mode, st0, err.c_str());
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

  // Always verify 1-rank all-pairs + canary + freeze, plus requested world_size if > 1.
  fails += test_all_pairs(1);
  if (world_size > 1) {
    fails += test_all_pairs(world_size);
  }

  // Zero-leak 30-cycle lifecycle test (VRAM + /proc/self/fd).
  fails += test_zero_leak_lifecycle(world_size >= 2 ? 2 : 1);

  if (run_abort_tests) {
    fails += run_2rank_init_abort("fault_duplicate_uuid", 0, 0, 4096, 4096,
                                  "duplicate GPU UUID");
    if (world_size >= 2) {
      fails += run_2rank_init_abort("fault_mismatched_data_bytes", 0, 1, 4096, 8192,
                                    "buffer size mismatch");
    }
    fails += test_fault_peer_early_crash();
    fails += test_fault_existing_file_preserved();
  }

  return fails == 0 ? 0 : 1;
}
