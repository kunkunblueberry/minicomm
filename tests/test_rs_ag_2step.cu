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
      std::fprintf(stderr, "[rs_ag_2step] CUDA failed at line %d\n", __LINE__);  \
      std::exit(2);                                                              \
    }                                                                            \
  } while (0)

__global__ void fill_u8_kernel(std::uint8_t* dst, std::size_t n, std::uint8_t val) {
  const std::size_t tid = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  const std::size_t stride = static_cast<std::size_t>(gridDim.x) * blockDim.x;
  for (std::size_t i = tid; i < n; i += stride) dst[i] = val;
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

void test_reduce_scatter(const minicomm::CommGroup& g, const minicomm::PeerCtrl& ctrl,
                         const minicomm::PeerMem& src, void* d_local, cudaStream_t stream) {
  const std::size_t rcounts[] = {0, 1, 3, 7, 16, 4097};
  int salt = 11;
  for (std::size_t rc : rcounts) {
    const std::size_t total = rc * static_cast<std::size_t>(g.world_size);
    // FP32 ReduceScatter
    std::vector<float> hin(total);
    for (std::size_t i = 0; i < total; ++i) hin[i] = fp32_val(g.rank, i, salt);
    if (total > 0) {
      CUDA_OK(cudaMemcpyAsync(src.ptrs[g.rank], hin.data(), total * sizeof(float),
                              cudaMemcpyHostToDevice, stream));
      CUDA_OK(cudaMemsetAsync(d_local, 0xA5, rc * sizeof(float), stream));
    }
    minicomm::launch_reduce_scatter_fp32(g, ctrl, src, d_local, rc, stream, (rc == 4097) ? 1 : 0,
                                         kTimeoutNs);
    CUDA_OK(cudaStreamSynchronize(stream));
    if (rc > 0) {
      std::vector<float> hout(rc);
      CUDA_OK(cudaMemcpy(hout.data(), d_local, rc * sizeof(float), cudaMemcpyDeviceToHost));
      const std::size_t off = static_cast<std::size_t>(g.rank) * rc;
      for (std::size_t i = 0; i < rc; ++i) {
        float exp = 0.0f;
        for (int r = 0; r < g.world_size; ++r) exp += fp32_val(r, off + i, salt);
        if (std::memcmp(&hout[i], &exp, sizeof(float)) != 0) std::exit(4);
      }
    }
    ++salt;

    // BF16 ReduceScatter
    std::vector<std::uint16_t> bhin(total);
    for (std::size_t i = 0; i < total; ++i) bhin[i] = bf16_val_bits(g.rank, i, salt);
    if (total > 0) {
      CUDA_OK(cudaMemcpyAsync(src.ptrs[g.rank], bhin.data(), total * sizeof(std::uint16_t),
                              cudaMemcpyHostToDevice, stream));
      CUDA_OK(cudaMemsetAsync(d_local, 0xA5, rc * sizeof(std::uint16_t), stream));
    }
    minicomm::launch_reduce_scatter_bf16(g, ctrl, src, d_local, rc, stream, 0, kTimeoutNs);
    CUDA_OK(cudaStreamSynchronize(stream));
    if (rc > 0) {
      std::vector<std::uint16_t> bhout(rc);
      CUDA_OK(cudaMemcpy(bhout.data(), d_local, rc * sizeof(std::uint16_t), cudaMemcpyDeviceToHost));
      const std::size_t off = static_cast<std::size_t>(g.rank) * rc;
      for (std::size_t i = 0; i < rc; ++i) {
        float acc = 0.0f;
        for (int r = 0; r < g.world_size; ++r) {
          acc += __bfloat162float(u16_to_bf16(bf16_val_bits(r, off + i, salt)));
        }
        if (bhout[i] != bf16_to_u16(__float2bfloat16_rn(acc))) std::exit(5);
      }
    }
    ++salt;
  }
}

void test_all_gather(const minicomm::CommGroup& g, const minicomm::PeerCtrl& ctrl,
                     const minicomm::PeerMem& src, void* d_local, cudaStream_t stream) {
  const std::size_t sizes[] = {0, 13, 4096, 65537};
  for (std::size_t sb : sizes) {
    std::vector<std::uint8_t> hin(sb);
    for (std::size_t i = 0; i < sb; ++i) {
      hin[i] = static_cast<std::uint8_t>((g.rank * 53u + i * 17u + sb) & 0xFFu);
    }
    if (sb > 0) {
      CUDA_OK(cudaMemcpyAsync(src.ptrs[g.rank], hin.data(), sb, cudaMemcpyHostToDevice, stream));
      CUDA_OK(cudaMemsetAsync(d_local, 0xA5, sb * static_cast<std::size_t>(g.world_size), stream));
    }
    minicomm::launch_all_gather(g, ctrl, src, d_local, sb, stream, (sb == 65537) ? 1 : 0,
                                kTimeoutNs);
    CUDA_OK(cudaStreamSynchronize(stream));
    if (sb > 0) {
      std::vector<std::uint8_t> hout(sb * static_cast<std::size_t>(g.world_size));
      CUDA_OK(cudaMemcpy(hout.data(), d_local, hout.size(), cudaMemcpyDeviceToHost));
      for (int r = 0; r < g.world_size; ++r) {
        for (std::size_t i = 0; i < sb; ++i) {
          const std::uint8_t exp = static_cast<std::uint8_t>((r * 53u + i * 17u + sb) & 0xFFu);
          if (hout[static_cast<std::size_t>(r) * sb + i] != exp) std::exit(6);
        }
      }
    }
  }
}

void test_2step_and_auto(const minicomm::CommGroup& g, const minicomm::PeerCtrl& ctrl2,
                         const minicomm::PeerCtrl& ctrl1, const minicomm::PeerMem& src,
                         const minicomm::PeerMem& dst, cudaStream_t stream,
                         minicomm::CommResources& res) {
  // Cover count=0, count < W (empty slices on higher ranks!), non-divisible tails, and >256 KiB.
  const std::size_t counts[] = {0, 1, 3, 7, 15, 257, 131073};
  int salt = 31;
  for (std::size_t c : counts) {
    // 2-step FP32
    std::vector<float> hin(c);
    for (std::size_t i = 0; i < c; ++i) hin[i] = fp32_val(g.rank, i, salt);
    if (c > 0) {
      CUDA_OK(cudaMemcpyAsync(src.ptrs[g.rank], hin.data(), c * sizeof(float),
                              cudaMemcpyHostToDevice, stream));
      CUDA_OK(cudaMemsetAsync(dst.ptrs[g.rank], 0xA5, c * sizeof(float), stream));
    }
    minicomm::launch_allreduce_2step_fp32(g, ctrl2, src, dst, c, stream, (c == 131073) ? 1 : 0,
                                          kTimeoutNs);
    CUDA_OK(cudaStreamSynchronize(stream));
    if (c > 0) {
      std::vector<float> hout(c);
      CUDA_OK(cudaMemcpy(hout.data(), dst.ptrs[g.rank], c * sizeof(float), cudaMemcpyDeviceToHost));
      for (std::size_t i = 0; i < c; ++i) {
        float exp = 0.0f;
        for (int r = 0; r < g.world_size; ++r) exp += fp32_val(r, i, salt);
        if (std::memcmp(&hout[i], &exp, sizeof(float)) != 0) std::exit(7);
      }
    }
    ++salt;

    // 2-step BF16
    std::vector<std::uint16_t> bhin(c);
    for (std::size_t i = 0; i < c; ++i) bhin[i] = bf16_val_bits(g.rank, i, salt);
    if (c > 0) {
      CUDA_OK(cudaMemcpyAsync(src.ptrs[g.rank], bhin.data(), c * sizeof(std::uint16_t),
                              cudaMemcpyHostToDevice, stream));
      CUDA_OK(cudaMemsetAsync(dst.ptrs[g.rank], 0xA5, c * sizeof(std::uint16_t), stream));
    }
    minicomm::launch_allreduce_2step_bf16(g, ctrl2, src, dst, c, stream, 0, kTimeoutNs);
    CUDA_OK(cudaStreamSynchronize(stream));
    if (c > 0) {
      std::vector<std::uint16_t> bhout(c);
      CUDA_OK(cudaMemcpy(bhout.data(), dst.ptrs[g.rank], c * sizeof(std::uint16_t),
                         cudaMemcpyDeviceToHost));
      for (std::size_t i = 0; i < c; ++i) {
        float acc = 0.0f;
        for (int r = 0; r < g.world_size; ++r) {
          acc += __bfloat162float(u16_to_bf16(bf16_val_bits(r, i, salt)));
        }
        if (bhout[i] != bf16_to_u16(__float2bfloat16_rn(acc))) std::exit(8);
      }
    }
    ++salt;
  }

  // depth=1 verification on 2-step (2 calls -> 4 epochs for all W>=1, slot 1 stays 0, verify values).
  constexpr std::size_t kD1C = 1025;
  std::vector<float> h_d1_in(kD1C);
  for (std::size_t i = 0; i < kD1C; ++i) h_d1_in[i] = fp32_val(g.rank, i, 55);
  CUDA_OK(cudaMemcpyAsync(src.ptrs[g.rank], h_d1_in.data(), kD1C * sizeof(float),
                          cudaMemcpyHostToDevice, stream));
  minicomm::launch_allreduce_2step_fp32(g, ctrl1, src, dst, kD1C, stream, 0, kTimeoutNs);
  CUDA_OK(cudaMemsetAsync(dst.ptrs[g.rank], 0xA5, kD1C * sizeof(float), stream));
  minicomm::launch_allreduce_2step_fp32(g, ctrl1, src, dst, kD1C, stream, 0, kTimeoutNs);
  CUDA_OK(cudaStreamSynchronize(stream));
  minicomm::ChannelCtrl h_c1{};
  CUDA_OK(cudaMemcpy(&h_c1, ctrl1.ptrs[g.rank], sizeof(h_c1), cudaMemcpyDeviceToHost));
  if (h_c1.gpu_seq.value != 4ULL) std::exit(9);
  for (int p = 0; p < g.world_size; ++p) {
    if (p != g.rank && (h_c1.ready[0][p].value != 4ULL || h_c1.ack[0][p].value != 4ULL ||
                        h_c1.ready[1][p].value != 0ULL || h_c1.ack[1][p].value != 0ULL)) {
      std::exit(10);
    }
  }
  std::vector<float> h_d1_out(kD1C);
  CUDA_OK(cudaMemcpy(h_d1_out.data(), dst.ptrs[g.rank], kD1C * sizeof(float),
                     cudaMemcpyDeviceToHost));
  for (std::size_t i = 0; i < kD1C; ++i) {
    float exp = 0.0f;
    for (int r = 0; r < g.world_size; ++r) exp += fp32_val(r, i, 55);
    if (std::memcmp(&h_d1_out[i], &exp, sizeof(float)) != 0) std::exit(14);
  }

  // Frozen CUDA Graph using auto-dispatch for BOTH FP32 & BF16 (small 1-shot + large >1MiB 2-step)
  // inside ONE single `res.freeze()` window with independent IPC dst buffers!
  constexpr std::size_t kSmallC = 256;
  constexpr std::size_t kBigC = 393216;  // 1.5 MiB FP32
  constexpr std::size_t kBigB = 786432;  // 1.5 MiB BF16
  const int dst_s_id = res.alloc_buffer(kSmallC * sizeof(float));
  const int src_b_id = res.alloc_buffer(kBigB * sizeof(std::uint16_t));
  const int dst_bs_id = res.alloc_buffer(kSmallC * sizeof(std::uint16_t));
  const int dst_b_id = res.alloc_buffer(kBigB * sizeof(std::uint16_t));
  const auto dst_small = res.buffer_mem(dst_s_id);
  const auto src_b = res.buffer_mem(src_b_id);
  const auto dst_bs = res.buffer_mem(dst_bs_id);
  const auto dst_b = res.buffer_mem(dst_b_id);

  std::vector<float> hin(kBigC);
  std::vector<std::uint16_t> bhin(kBigB);
  for (std::size_t i = 0; i < kBigC; ++i) hin[i] = fp32_val(g.rank, i, 99);
  for (std::size_t i = 0; i < kBigB; ++i) bhin[i] = bf16_val_bits(g.rank, i, 101);
  CUDA_OK(cudaMemcpy(src.ptrs[g.rank], hin.data(), kBigC * sizeof(float), cudaMemcpyHostToDevice));
  CUDA_OK(cudaMemcpy(src_b.ptrs[g.rank], bhin.data(), kBigB * sizeof(std::uint16_t),
                     cudaMemcpyHostToDevice));
  minicomm::ChannelCtrl h_c2_b{}, h_c2_a{};
  CUDA_OK(cudaMemcpy(&h_c2_b, ctrl2.ptrs[g.rank], sizeof(h_c2_b), cudaMemcpyDeviceToHost));

  cudaGraph_t gr = nullptr, bgr = nullptr;
  cudaGraphExec_t ge = nullptr, bge = nullptr;
  CUDA_OK(cudaStreamBeginCapture(stream, cudaStreamCaptureModeGlobal));
  minicomm::launch_allreduce_fp32(g, ctrl2, src, dst_small, kSmallC, stream, 0, kTimeoutNs);
  minicomm::launch_allreduce_fp32(g, ctrl2, src, dst, kBigC, stream, 0, kTimeoutNs);
  CUDA_OK(cudaStreamEndCapture(stream, &gr));
  CUDA_OK(cudaGraphInstantiate(&ge, gr, nullptr, nullptr, 0));

  CUDA_OK(cudaStreamBeginCapture(stream, cudaStreamCaptureModeGlobal));
  minicomm::launch_allreduce_bf16(g, ctrl2, src_b, dst_bs, kSmallC, stream, 0, kTimeoutNs);
  minicomm::launch_allreduce_bf16(g, ctrl2, src_b, dst_b, kBigB, stream, 0, kTimeoutNs);
  CUDA_OK(cudaStreamEndCapture(stream, &bgr));
  CUDA_OK(cudaGraphInstantiate(&bge, bgr, nullptr, nullptr, 0));

  res.freeze();
  const auto wb = minicomm::wrap_stats();
  for (int rep = 0; rep < 3; ++rep) {
    fill_u8_kernel<<<8, 256, 0, stream>>>(static_cast<std::uint8_t*>(dst_small.ptrs[g.rank]),
                                          kSmallC * sizeof(float), 0xA5u);
    fill_u8_kernel<<<32, 256, 0, stream>>>(static_cast<std::uint8_t*>(dst.ptrs[g.rank]),
                                           kBigC * sizeof(float), 0xA5u);
    CUDA_OK(cudaGraphLaunch(ge, stream));
    fill_u8_kernel<<<8, 256, 0, stream>>>(static_cast<std::uint8_t*>(dst_bs.ptrs[g.rank]),
                                          kSmallC * sizeof(std::uint16_t), 0xA5u);
    fill_u8_kernel<<<32, 256, 0, stream>>>(static_cast<std::uint8_t*>(dst_b.ptrs[g.rank]),
                                           kBigB * sizeof(std::uint16_t), 0xA5u);
    CUDA_OK(cudaGraphLaunch(bge, stream));
  }
  const auto wa = minicomm::wrap_stats();
  minicomm::reset_runtime_freeze_for_test();
  if (std::memcmp(&wb, &wa, sizeof(wb)) != 0) std::exit(11);
  CUDA_OK(cudaStreamSynchronize(stream));

  CUDA_OK(cudaMemcpy(&h_c2_a, ctrl2.ptrs[g.rank], sizeof(h_c2_a), cudaMemcpyDeviceToHost));
  const std::uint64_t exp_delta = 6ULL * ((g.world_size > 2) ? 3ULL : 2ULL);
  if (h_c2_a.gpu_seq.value != h_c2_b.gpu_seq.value + exp_delta) std::exit(12);

  std::vector<float> hsout(kSmallC), hout(kBigC);
  std::vector<std::uint16_t> bhsout(kSmallC), bhout(kBigB);
  CUDA_OK(cudaMemcpy(hsout.data(), dst_small.ptrs[g.rank], kSmallC * sizeof(float),
                     cudaMemcpyDeviceToHost));
  CUDA_OK(cudaMemcpy(hout.data(), dst.ptrs[g.rank], kBigC * sizeof(float), cudaMemcpyDeviceToHost));
  CUDA_OK(cudaMemcpy(bhsout.data(), dst_bs.ptrs[g.rank], kSmallC * sizeof(std::uint16_t),
                     cudaMemcpyDeviceToHost));
  CUDA_OK(cudaMemcpy(bhout.data(), dst_b.ptrs[g.rank], kBigB * sizeof(std::uint16_t),
                     cudaMemcpyDeviceToHost));
  for (std::size_t i = 0; i < kSmallC; ++i) {
    float exp = 0.0f, bacc = 0.0f;
    for (int r = 0; r < g.world_size; ++r) {
      exp += fp32_val(r, i, 99);
      bacc += __bfloat162float(u16_to_bf16(bf16_val_bits(r, i, 101)));
    }
    if (std::memcmp(&hsout[i], &exp, sizeof(float)) != 0) std::exit(15);
    if (bhsout[i] != bf16_to_u16(__float2bfloat16_rn(bacc))) std::exit(18);
  }
  for (std::size_t i = 0; i < kBigC; ++i) {
    float exp = 0.0f;
    for (int r = 0; r < g.world_size; ++r) exp += fp32_val(r, i, 99);
    if (std::memcmp(&hout[i], &exp, sizeof(float)) != 0) std::exit(13);
  }
  for (std::size_t i = 0; i < kBigB; ++i) {
    float bacc = 0.0f;
    for (int r = 0; r < g.world_size; ++r) bacc += __bfloat162float(u16_to_bf16(bf16_val_bits(r, i, 101)));
    if (bhout[i] != bf16_to_u16(__float2bfloat16_rn(bacc))) std::exit(19);
  }
  cudaGraphExecDestroy(bge);
  cudaGraphDestroy(bgr);
  cudaGraphExecDestroy(ge);
  cudaGraphDestroy(gr);
}

void run_rank(int rank, int world_size, int gpu_offset, const std::string& uds) {
  minicomm::CommResources res;
  res.init(minicomm::ResourceConfig{rank, world_size, rank + gpu_offset, uds, 15000});
  const minicomm::CommGroup g = res.group();

  constexpr std::size_t kBufBytes = 2u * 1024u * 1024u;  // 2 MiB
  const int ctrl2_id = res.alloc_buffer(sizeof(minicomm::ChannelCtrl));
  const int ctrl1_id = res.alloc_buffer(sizeof(minicomm::ChannelCtrl));
  const int src_id = res.alloc_buffer(kBufBytes);
  const int dst_id = res.alloc_buffer(kBufBytes);

  const auto ctrl2 = minicomm::make_peer_ctrl(g, res.buffer_mem(ctrl2_id), 2);
  const auto ctrl1 = minicomm::make_peer_ctrl(g, res.buffer_mem(ctrl1_id), 1);
  const auto src = res.buffer_mem(src_id);
  const auto dst = res.buffer_mem(dst_id);

  cudaStream_t stream = nullptr;
  void* d_local = nullptr;
  CUDA_OK(cudaStreamCreate(&stream));
  CUDA_OK(cudaMalloc(&d_local, kBufBytes));

  test_reduce_scatter(g, ctrl2, src, d_local, stream);
  test_all_gather(g, ctrl2, src, d_local, stream);
  test_2step_and_auto(g, ctrl2, ctrl1, src, dst, stream, res);

  cudaFree(d_local);
  cudaStreamDestroy(stream);
  res.destroy();

  if (rank == 0) {
    std::printf(
        "[rs_ag_2step] PASS (W=%d, ReduceScatter FP32/BF16 + AllGather + 2-step/auto AllReduce "
        "depth=1/2 + frozen Graph, wrap +0)\n",
        world_size);
    std::fflush(stdout);
  }
  std::exit(0);
}

int run_death_tests() {
  const auto expect_abort = [](const char* label, auto fn) -> int {
    const pid_t pid = ::fork();
    if (pid < 0) return 1;
    if (pid == 0) { fn(); std::exit(0); }
    int st = 0;
    if (::waitpid(pid, &st, 0) < 0 || !WIFSIGNALED(st) || WTERMSIG(st) != SIGABRT) {
      std::fprintf(stderr, "[rs_ag_2step] death test %s FAILED (status=0x%x)\n", label, st);
      return 1;
    }
    return 0;
  };
  alignas(128) std::uint8_t c0[sizeof(minicomm::ChannelCtrl)]{}, c1[sizeof(minicomm::ChannelCtrl)]{};
  alignas(16) std::uint8_t s0[1024]{}, s1[1024]{}, d0[1024]{};
  const minicomm::CommGroup g{0, 2};
  minicomm::PeerCtrl ctrl{{reinterpret_cast<minicomm::ChannelCtrl*>(c0),
                           reinterpret_cast<minicomm::ChannelCtrl*>(c1)},
                          sizeof(minicomm::ChannelCtrl), 2};
  minicomm::PeerMem src{{s0, s1}, 1024};

  int fails = 0;
  fails += expect_abort("2step_src_overlaps_peer_dst", [&]() {
    minicomm::PeerMem bad_dst{{d0, s0}, 1024};
    minicomm::launch_allreduce_2step_fp32(g, ctrl, src, bad_dst, 16, nullptr);
  });
  fails += expect_abort("2step_dst_overlaps_peer_dst", [&]() {
    minicomm::PeerMem ovl_dst{{d0, d0 + 16}, 512};
    minicomm::launch_allreduce_2step_fp32(g, ctrl, src, ovl_dst, 8, nullptr);
  });
  fails += expect_abort("auto_small_src_overlaps_peer_dst", [&]() {
    minicomm::PeerMem bad_dst{{d0, s0}, 1024};
    minicomm::launch_allreduce_fp32(g, ctrl, src, bad_dst, 8, nullptr);
  });
  fails += expect_abort("rs_recv_count_overflow", [&]() {
    minicomm::launch_reduce_scatter_fp32(g, ctrl, src, d0, (static_cast<std::size_t>(-1) / 8u) + 1u,
                                         nullptr);
  });
  fails += expect_abort("ag_send_bytes_overflow", [&]() {
    // Place ctrl (0x10000/0x20000) and dst (0x40000) strictly BELOW src (0x100000/0x200000)
    // with src.bytes == sb so removing the overflow guard passes all overlap/capacity checks!
    const std::size_t sb = (static_cast<std::size_t>(-1) / 2u) + 1u;
    minicomm::PeerCtrl lo_ctrl{{reinterpret_cast<minicomm::ChannelCtrl*>(0x10000ULL),
                                reinterpret_cast<minicomm::ChannelCtrl*>(0x20000ULL)},
                               sizeof(minicomm::ChannelCtrl), 2};
    minicomm::PeerMem big_src{{reinterpret_cast<void*>(0x100000ULL),
                               reinterpret_cast<void*>(0x200000ULL)}, sb};
    minicomm::launch_all_gather(g, lo_ctrl, big_src, reinterpret_cast<void*>(0x40000ULL), sb,
                                nullptr);
  });
  if (fails == 0) {
    std::printf("[rs_ag_2step] PASS (5/5 SIGABRT death tests)\n");
    std::fflush(stdout);
  }
  return fails;
}

int run_world(int world_size, int gpu_offset) {
  const std::string uds = "/tmp/minicomm_rsag_" + std::to_string(static_cast<long>(::getpid())) +
                          "_w" + std::to_string(world_size) + ".sock";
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
      std::fprintf(stderr, "[rs_ag_2step] W=%d rank %d failed (status=0x%x)\n", world_size, r, st);
      ++fails;
    }
  }
  return fails;
}

}  // namespace

int main(int argc, char** argv) {
  int max_w = 2, gpu_offset = 0;
  bool run_abort = true;
  for (int i = 1; i < argc; ++i) {
    if (std::strcmp(argv[i], "--no-abort-tests") == 0) run_abort = false;
    else if (std::strcmp(argv[i], "--gpu-offset") == 0 && i + 1 < argc) gpu_offset = std::atoi(argv[++i]);
    else max_w = std::atoi(argv[i]);
  }
  if (max_w < 1 || max_w > minicomm::kMaxRanks || gpu_offset < 0 ||
      gpu_offset > minicomm::kMaxRanks - max_w) return 1;
  int fails = 0;
  if (run_abort) fails += run_death_tests();
  const int ws_list[] = {1, 2, 3, 4, 8};
  for (int w : ws_list) {
    if (w > max_w) break;
    fails += run_world(w, gpu_offset);
  }
  return fails == 0 ? 0 : 1;
}
