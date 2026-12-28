#include "minicomm/allreduce.cuh"
#include "minicomm/resources.hpp"

#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <sys/wait.h>
#include <unistd.h>

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

namespace {

constexpr std::uint64_t kTimeoutNs = 5000000000ULL;

#define CUDA_OK(expr)                                                            \
  do {                                                                           \
    if ((expr) != cudaSuccess) {                                                 \
      std::fprintf(stderr, "[allreduce] CUDA failed at line %d\n", __LINE__);    \
      std::exit(2);                                                              \
    }                                                                            \
  } while (0)

__global__ void fill_u8_kernel(std::uint8_t* dst, std::size_t n, std::uint8_t val) {
  const std::size_t tid = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  const std::size_t stride = static_cast<std::size_t>(gridDim.x) * blockDim.x;
  for (std::size_t i = tid; i < n; i += stride) dst[i] = val;
}

__global__ void delay_ns_kernel(std::uint64_t ns) {
  if (blockIdx.x == 0 && threadIdx.x == 0) {
    const std::uint64_t t0 = minicomm::globaltimer_ns();
    while (minicomm::globaltimer_ns() - t0 < ns) {
    }
  }
}

float fp32_val(int rank, std::size_t idx, int salt) {
  const int v = static_cast<int>((rank * 37 + idx * 13 + salt * 7) % 199) - 99;
  return static_cast<float>(v) * 0.0625f;
}

std::uint16_t bf16_to_u16(__nv_bfloat16 b) {
  std::uint16_t u = 0;
  std::memcpy(&u, static_cast<const void*>(&b), sizeof(u));
  return u;
}

__nv_bfloat16 u16_to_bf16(std::uint16_t u) {
  __nv_bfloat16 b{};
  std::memcpy(static_cast<void*>(&b), &u, sizeof(b));
  return b;
}

std::uint16_t bf16_val_bits(int rank, std::size_t idx, int salt) {
  return bf16_to_u16(__float2bfloat16_rn(fp32_val(rank, idx, salt)));
}

void verify_fp32_case(const minicomm::CommGroup& g, const minicomm::PeerCtrl& ctrl,
                      const minicomm::PeerMem& src, float* d_dst, std::size_t count, int salt,
                      int max_ctas, bool slow_rank0, cudaStream_t stream) {
  std::vector<float> h_in(count);
  for (std::size_t i = 0; i < count; ++i) h_in[i] = fp32_val(g.rank, i, salt);
  if (count > 0) {
    CUDA_OK(cudaMemcpyAsync(src.ptrs[g.rank], h_in.data(), count * sizeof(float),
                            cudaMemcpyHostToDevice, stream));
    CUDA_OK(cudaMemsetAsync(d_dst, 0xA5, count * sizeof(float), stream));
  }
  if (slow_rank0 && g.rank == 0) {
    delay_ns_kernel<<<1, 1, 0, stream>>>(2000000ULL);  // 2 ms slow rank 0
  }
  minicomm::launch_allreduce_1shot_fp32(g, ctrl, src, d_dst, count, stream, max_ctas, kTimeoutNs);
  CUDA_OK(cudaGetLastError());
  CUDA_OK(cudaStreamSynchronize(stream));
  if (count == 0) return;

  std::vector<float> h_out(count);
  CUDA_OK(cudaMemcpy(h_out.data(), d_dst, count * sizeof(float), cudaMemcpyDeviceToHost));
  for (std::size_t i = 0; i < count; ++i) {
    float exp = 0.0f;
    for (int r = 0; r < g.world_size; ++r) exp += fp32_val(r, i, salt);
    if (std::memcmp(&h_out[i], &exp, sizeof(float)) != 0) {
      std::fprintf(stderr, "[allreduce] FP32 W=%d r=%d count=%zu idx=%zu got=%f exp=%f\n",
                   g.world_size, g.rank, count, i, h_out[i], exp);
      std::exit(4);
    }
  }
}

void verify_bf16_case(const minicomm::CommGroup& g, const minicomm::PeerCtrl& ctrl,
                      const minicomm::PeerMem& src, __nv_bfloat16* d_dst, std::size_t count,
                      int salt, int max_ctas, cudaStream_t stream) {
  std::vector<std::uint16_t> h_in(count);
  for (std::size_t i = 0; i < count; ++i) h_in[i] = bf16_val_bits(g.rank, i, salt);
  if (count > 0) {
    CUDA_OK(cudaMemcpyAsync(src.ptrs[g.rank], h_in.data(), count * sizeof(std::uint16_t),
                            cudaMemcpyHostToDevice, stream));
    CUDA_OK(cudaMemsetAsync(d_dst, 0xA5, count * sizeof(std::uint16_t), stream));
  }
  minicomm::launch_allreduce_1shot_bf16(g, ctrl, src, d_dst, count, stream, max_ctas, kTimeoutNs);
  CUDA_OK(cudaGetLastError());
  CUDA_OK(cudaStreamSynchronize(stream));
  if (count == 0) return;

  std::vector<std::uint16_t> h_out(count);
  CUDA_OK(cudaMemcpy(h_out.data(), d_dst, count * sizeof(std::uint16_t), cudaMemcpyDeviceToHost));
  for (std::size_t i = 0; i < count; ++i) {
    float acc = 0.0f;
    for (int r = 0; r < g.world_size; ++r) {
      acc += __bfloat162float(u16_to_bf16(bf16_val_bits(r, i, salt)));
    }
    const std::uint16_t exp_bits = bf16_to_u16(__float2bfloat16_rn(acc));
    if (h_out[i] != exp_bits) {
      std::fprintf(stderr, "[allreduce] BF16 W=%d r=%d count=%zu idx=%zu got=0x%04x exp=0x%04x\n",
                   g.world_size, g.rank, count, i, h_out[i], exp_bits);
      std::exit(5);
    }
  }
}

void run_rank(int rank, int world_size, int gpu_offset, const std::string& uds) {
  minicomm::CommResources res;
  res.init(minicomm::ResourceConfig{rank, world_size, rank + gpu_offset, uds, 15000});
  const minicomm::CommGroup g = res.group();

  constexpr std::size_t kMaxCount = 262144;  // 1 MiB FP32 / 512 KiB BF16
  constexpr std::size_t kMaxBytes = kMaxCount * sizeof(float);
  const int ctrl2_id = res.alloc_buffer(sizeof(minicomm::ChannelCtrl));
  const int ctrl1_id = res.alloc_buffer(sizeof(minicomm::ChannelCtrl));
  const int src_id = res.alloc_buffer(kMaxBytes);

  const auto ctrl2 = minicomm::make_peer_ctrl(g, res.buffer_mem(ctrl2_id), 2);
  const auto ctrl1 = minicomm::make_peer_ctrl(g, res.buffer_mem(ctrl1_id), 1);
  const auto src = res.buffer_mem(src_id);

  cudaStream_t stream = nullptr;
  void* d_dst = nullptr;
  CUDA_OK(cudaStreamCreate(&stream));
  CUDA_OK(cudaMalloc(&d_dst, kMaxBytes));

  // 1) Exhaustive count sweep (0, tails, 8 KiB fused boundary 2048/2049 & 4096/4097, 64 KiB, 1 MiB).
  const std::size_t counts[] = {0, 1, 3, 7, 8, 15, 257, 2048, 2049, 4096, 4097, 16385, kMaxCount};
  int salt = 1;
  for (std::size_t c : counts) {
    verify_fp32_case(g, ctrl2, src, static_cast<float*>(d_dst), c, salt++, 0, c == 257, stream);
    verify_bf16_case(g, ctrl2, src, static_cast<__nv_bfloat16*>(d_dst), c, salt++, 0, stream);
  }

  // 2) max_ctas=1 on large >64 KiB payload (forces grid-stride 1-CTA path) & max_ctas=2 (< W on W=4).
  verify_fp32_case(g, ctrl2, src, static_cast<float*>(d_dst), 32768, salt++, 1, false, stream);
  verify_bf16_case(g, ctrl2, src, static_cast<__nv_bfloat16*>(d_dst), 65537, salt++, 2, stream);

  // 3) depth=1 multi-round verification on BOTH fused (e=1,2) and multi-CTA (e=3,4):
  // both paths hit an even epoch so regressing either to `(e-1)&1` writes slot 1 and fails!
  verify_fp32_case(g, ctrl1, src, static_cast<float*>(d_dst), 1025, salt++, 0, false, stream);
  verify_fp32_case(g, ctrl1, src, static_cast<float*>(d_dst), 1025, salt++, 0, false, stream);
  verify_fp32_case(g, ctrl1, src, static_cast<float*>(d_dst), 20000, salt++, 0, false, stream);
  verify_fp32_case(g, ctrl1, src, static_cast<float*>(d_dst), 20000, salt++, 0, false, stream);
  minicomm::ChannelCtrl h_c1{};
  CUDA_OK(cudaMemcpy(&h_c1, ctrl1.ptrs[rank], sizeof(h_c1), cudaMemcpyDeviceToHost));
  if (h_c1.gpu_seq.value != 4ULL) std::exit(6);
  for (int p = 0; p < world_size; ++p) {
    if (p != rank && (h_c1.ready[0][p].value != 4ULL || h_c1.ack[0][p].value != 4ULL ||
                      h_c1.ready[1][p].value != 0ULL || h_c1.ack[1][p].value != 0ULL)) {
      std::exit(7);
    }
  }

  // 4) Frozen CUDA Graph mixing empty (0) + fused (257) + multi-CTA (20000) for BOTH FP32 & BF16
  // inside ONE single `res.freeze()` window (wrap +0) with independent outputs & seq +24 check!
  constexpr std::size_t kSmallCount = 257;
  constexpr std::size_t kGraphCount = 20000;  // 80 KiB FP32 / 40 KiB BF16 (> 8 KiB -> multi-CTA)
  const int src_b_id = res.alloc_buffer(kGraphCount * sizeof(std::uint16_t));
  const auto src_b = res.buffer_mem(src_b_id);
  void *d_dst_small = nullptr, *d_bdst_small = nullptr, *d_bdst = nullptr;
  CUDA_OK(cudaMalloc(&d_dst_small, kSmallCount * sizeof(float)));
  CUDA_OK(cudaMalloc(&d_bdst_small, kSmallCount * sizeof(std::uint16_t)));
  CUDA_OK(cudaMalloc(&d_bdst, kGraphCount * sizeof(std::uint16_t)));

  std::vector<float> h_gin(kGraphCount);
  std::vector<std::uint16_t> h_bgin(kGraphCount);
  for (std::size_t i = 0; i < kGraphCount; ++i) {
    h_gin[i] = fp32_val(rank, i, 77);
    h_bgin[i] = bf16_val_bits(rank, i, 88);
  }
  CUDA_OK(cudaMemcpy(src.ptrs[rank], h_gin.data(), kGraphCount * sizeof(float),
                     cudaMemcpyHostToDevice));
  CUDA_OK(cudaMemcpy(src_b.ptrs[rank], h_bgin.data(), kGraphCount * sizeof(std::uint16_t),
                     cudaMemcpyHostToDevice));

  minicomm::ChannelCtrl h_c2_before{}, h_c2_after{};
  CUDA_OK(cudaMemcpy(&h_c2_before, ctrl2.ptrs[rank], sizeof(h_c2_before), cudaMemcpyDeviceToHost));

  cudaGraph_t graph = nullptr, bgr = nullptr;
  cudaGraphExec_t graph_exec = nullptr, bge = nullptr;
  CUDA_OK(cudaStreamBeginCapture(stream, cudaStreamCaptureModeGlobal));
  minicomm::launch_allreduce_1shot_fp32(g, ctrl2, src, d_dst, 0, stream, 0, kTimeoutNs);
  minicomm::launch_allreduce_1shot_fp32(g, ctrl2, src, d_dst_small, kSmallCount, stream, 0,
                                       kTimeoutNs);
  minicomm::launch_allreduce_1shot_fp32(g, ctrl2, src, d_dst, kGraphCount, stream, 0, kTimeoutNs);
  CUDA_OK(cudaStreamEndCapture(stream, &graph));
  CUDA_OK(cudaGraphInstantiate(&graph_exec, graph, nullptr, nullptr, 0));

  CUDA_OK(cudaStreamBeginCapture(stream, cudaStreamCaptureModeGlobal));
  minicomm::launch_allreduce_1shot_bf16(g, ctrl2, src_b, d_bdst, 0, stream, 0, kTimeoutNs);
  minicomm::launch_allreduce_1shot_bf16(g, ctrl2, src_b, d_bdst_small, kSmallCount, stream, 0,
                                       kTimeoutNs);
  minicomm::launch_allreduce_1shot_bf16(g, ctrl2, src_b, d_bdst, kGraphCount, stream, 0,
                                       kTimeoutNs);
  CUDA_OK(cudaStreamEndCapture(stream, &bgr));
  CUDA_OK(cudaGraphInstantiate(&bge, bgr, nullptr, nullptr, 0));

  res.freeze();
  const auto wb = minicomm::wrap_stats();
  for (int rep = 0; rep < 4; ++rep) {
    fill_u8_kernel<<<8, 256, 0, stream>>>(static_cast<std::uint8_t*>(d_dst_small),
                                          kSmallCount * sizeof(float), 0xA5u);
    fill_u8_kernel<<<32, 256, 0, stream>>>(static_cast<std::uint8_t*>(d_dst),
                                           kGraphCount * sizeof(float), 0xA5u);
    CUDA_OK(cudaGraphLaunch(graph_exec, stream));
    fill_u8_kernel<<<8, 256, 0, stream>>>(static_cast<std::uint8_t*>(d_bdst_small),
                                          kSmallCount * sizeof(std::uint16_t), 0xA5u);
    fill_u8_kernel<<<32, 256, 0, stream>>>(static_cast<std::uint8_t*>(d_bdst),
                                           kGraphCount * sizeof(std::uint16_t), 0xA5u);
    CUDA_OK(cudaGraphLaunch(bge, stream));
  }
  const auto wa = minicomm::wrap_stats();
  minicomm::reset_runtime_freeze_for_test();
  if (std::memcmp(&wb, &wa, sizeof(wb)) != 0) std::exit(8);
  CUDA_OK(cudaStreamSynchronize(stream));

  CUDA_OK(cudaMemcpy(&h_c2_after, ctrl2.ptrs[rank], sizeof(h_c2_after), cudaMemcpyDeviceToHost));
  if (h_c2_after.gpu_seq.value != h_c2_before.gpu_seq.value + 24ULL) std::exit(10);

  std::vector<float> h_sout(kSmallCount), h_gout(kGraphCount);
  std::vector<std::uint16_t> h_bsout(kSmallCount), h_bgout(kGraphCount);
  CUDA_OK(cudaMemcpy(h_sout.data(), d_dst_small, kSmallCount * sizeof(float),
                     cudaMemcpyDeviceToHost));
  CUDA_OK(cudaMemcpy(h_gout.data(), d_dst, kGraphCount * sizeof(float), cudaMemcpyDeviceToHost));
  CUDA_OK(cudaMemcpy(h_bsout.data(), d_bdst_small, kSmallCount * sizeof(std::uint16_t),
                     cudaMemcpyDeviceToHost));
  CUDA_OK(cudaMemcpy(h_bgout.data(), d_bdst, kGraphCount * sizeof(std::uint16_t),
                     cudaMemcpyDeviceToHost));
  for (std::size_t i = 0; i < kSmallCount; ++i) {
    float exp = 0.0f, bacc = 0.0f;
    for (int r = 0; r < world_size; ++r) {
      exp += fp32_val(r, i, 77);
      bacc += __bfloat162float(u16_to_bf16(bf16_val_bits(r, i, 88)));
    }
    if (std::memcmp(&h_sout[i], &exp, sizeof(float)) != 0) std::exit(11);
    if (h_bsout[i] != bf16_to_u16(__float2bfloat16_rn(bacc))) std::exit(14);
  }
  for (std::size_t i = 0; i < kGraphCount; ++i) {
    float exp = 0.0f, bacc = 0.0f;
    for (int r = 0; r < world_size; ++r) {
      exp += fp32_val(r, i, 77);
      bacc += __bfloat162float(u16_to_bf16(bf16_val_bits(r, i, 88)));
    }
    if (std::memcmp(&h_gout[i], &exp, sizeof(float)) != 0) std::exit(9);
    if (h_bgout[i] != bf16_to_u16(__float2bfloat16_rn(bacc))) std::exit(15);
  }
  cudaGraphExecDestroy(bge);
  cudaGraphDestroy(bgr);
  cudaGraphExecDestroy(graph_exec);
  cudaGraphDestroy(graph);
  cudaFree(d_bdst);
  cudaFree(d_bdst_small);
  cudaFree(d_dst_small);
  cudaFree(d_dst);
  cudaStreamDestroy(stream);
  res.destroy();

  if (rank == 0) {
    std::printf(
        "[allreduce] PASS (W=%d, FP32+BF16 %zu counts + slow-rank + max_ctas=1/2 + depth=1 + "
        "FP32&BF16 4x frozen mixed-empty Graph, wrap +0)\n",
        world_size, sizeof(counts) / sizeof(counts[0]));
    std::fflush(stdout);
  }
  std::exit(0);
}

int run_death_tests() {
  const auto expect_abort = [](const char* label, auto fn) -> int {
    const pid_t pid = ::fork();
    if (pid < 0) return 1;
    if (pid == 0) {
      fn();
      std::exit(0);
    }
    int st = 0;
    if (::waitpid(pid, &st, 0) < 0 || !WIFSIGNALED(st) || WTERMSIG(st) != SIGABRT) {
      std::fprintf(stderr, "[allreduce] death test %s FAILED (status=0x%x)\n", label, st);
      return 1;
    }
    return 0;
  };
  alignas(128) std::uint8_t c0[sizeof(minicomm::ChannelCtrl)]{};
  alignas(128) std::uint8_t c1[sizeof(minicomm::ChannelCtrl)]{};
  alignas(16) std::uint8_t s0[1024]{}, s1[1024]{}, d0[1024]{};
  const minicomm::CommGroup g{0, 2};
  minicomm::PeerCtrl ctrl{{reinterpret_cast<minicomm::ChannelCtrl*>(c0),
                           reinterpret_cast<minicomm::ChannelCtrl*>(c1)},
                          sizeof(minicomm::ChannelCtrl), 2};
  minicomm::PeerMem src{{s0, s1}, 1024};

  int fails = 0;
  fails += expect_abort("dst_overlaps_local_src", [&]() {
    minicomm::launch_allreduce_1shot_fp32(g, ctrl, src, s0, 16, nullptr);
  });
  fails += expect_abort("dst_overlaps_peer_ctrl", [&]() {
    minicomm::launch_allreduce_1shot_fp32(g, ctrl, src, c1, 16, nullptr);
  });
  fails += expect_abort("dst_misaligned_16B", [&]() {
    minicomm::launch_allreduce_1shot_fp32(g, ctrl, src, d0 + 4, 16, nullptr);
  });
  fails += expect_abort("bad_max_ctas", [&]() {
    minicomm::launch_allreduce_1shot_fp32(g, ctrl, src, d0, 16, nullptr, 65536);
  });
  fails += expect_abort("src_overlaps_peer_ctrl", [&]() {
    minicomm::PeerMem bad_src{{c1, s1}, 1024};  // rank 0 src overlaps rank 1 ctrl!
    minicomm::launch_allreduce_1shot_fp32(g, ctrl, bad_src, d0, 16, nullptr);
  });
  fails += expect_abort("count_mul_overflow", [&]() {
    // (SIZE_MAX / 4) + 1 wraps to 0 when multiplied by sizeof(float)==4 without overflow guard!
    minicomm::launch_allreduce_1shot_fp32(g, ctrl, src, d0, (static_cast<std::size_t>(-1) / 4u) + 1u,
                                          nullptr);
  });
  if (fails == 0) {
    std::printf("[allreduce] PASS (6/6 SIGABRT death tests)\n");
    std::fflush(stdout);
  }
  return fails;
}

int run_world(int world_size, int gpu_offset) {
  const std::string uds = "/tmp/minicomm_allreduce_" +
                          std::to_string(static_cast<long>(::getpid())) + "_w" +
                          std::to_string(world_size) + ".sock";
  pid_t pids[minicomm::kMaxRanks]{};
  for (int r = 0; r < world_size; ++r) {
    const pid_t pid = ::fork();
    if (pid < 0) return 1;
    if (pid == 0) run_rank(r, world_size, gpu_offset, uds);
    pids[r] = pid;
  }
  int fails = 0;
  for (int r = 0; r < world_size; ++r) {
    int st = 0;
    if (::waitpid(pids[r], &st, 0) < 0 || !WIFEXITED(st) || WEXITSTATUS(st) != 0) {
      std::fprintf(stderr, "[allreduce] W=%d rank %d failed (status=0x%x)\n", world_size, r, st);
      ++fails;
    }
  }
  return fails;
}

}  // namespace

int main(int argc, char** argv) {
  int max_w = 2;
  int gpu_offset = 0;
  bool run_abort = true;
  for (int i = 1; i < argc; ++i) {
    if (std::strcmp(argv[i], "--no-abort-tests") == 0) {
      run_abort = false;
    } else if (std::strcmp(argv[i], "--gpu-offset") == 0 && i + 1 < argc) {
      gpu_offset = std::atoi(argv[++i]);
    } else {
      max_w = std::atoi(argv[i]);
    }
  }
  if (max_w < 1 || max_w > minicomm::kMaxRanks || gpu_offset < 0 ||
      gpu_offset > minicomm::kMaxRanks - max_w) {
    return 1;
  }
  int fails = 0;
  if (run_abort) fails += run_death_tests();
  const int ws_list[] = {1, 2, 3, 4, 8};
  for (int w : ws_list) {
    if (w > max_w) break;
    fails += run_world(w, gpu_offset);
  }
  return fails == 0 ? 0 : 1;
}
