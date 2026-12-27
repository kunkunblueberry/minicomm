#include "minicomm/bootstrap.hpp"
#include "minicomm/moe_combine.cuh"
#include "minicomm/resources.hpp"

#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <sys/wait.h>
#include <unistd.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>
namespace {
constexpr std::uint64_t kTimeoutNs = 5000000000ULL;
#define CUDA_OK(expr)                                                              \
  do {                                                                             \
    if ((expr) != cudaSuccess) {                                                   \
      std::fprintf(stderr, "[moe_combine] CUDA failed at line %d\n", __LINE__);    \
      std::exit(2);                                                                \
    }                                                                              \
  } while (0)

// Non-symmetric per-expert transform f_e(x, d): permuting experts or dropping weights fails!
__host__ __device__ __forceinline__ float expert_transform(float x, int eid, int d) {
  const float scale = 1.0f + 0.00390625f * static_cast<float>((eid % 64) + 1);
  const float bias = 0.015625f * static_cast<float>(((eid * 17 + d) % 13) - 6);
  return fmaf(x, scale, bias);
}

// Local expert compute + K-order FP32 weighted reduction into BF16 `partial_out[(src*M + i)*H]`.
__global__ void local_expert_reduce_kernel(minicomm::CommGroup g, minicomm::MoEShape s,
                                           minicomm::MoEDispatchRecv recv,
                                           __nv_bfloat16* __restrict__ partial_out) {
  const int me = g.rank;
  const int ws = g.world_size;
  const int max_m = s.max_tokens;
  const int k_top = s.top_k;
  const int h = s.hidden_dim;
  const int e_per = s.num_experts / ws;
  const int e_lo = me * e_per;
  const int e_hi = e_lo + e_per;

  const int total_slots = ws * max_m;
  const auto* rx_tok = static_cast<const __nv_bfloat16*>(recv.recv_tokens);
  for (int slot = static_cast<int>(blockIdx.x); slot < total_slots;
       slot += static_cast<int>(gridDim.x)) {
    const int src = slot / max_m;
    const int i = slot % max_m;
    if (i >= recv.recv_counts[src]) continue;
    for (int d = static_cast<int>(threadIdx.x); d < h; d += static_cast<int>(blockDim.x)) {
      const float x = __bfloat162float(rx_tok[static_cast<std::size_t>(slot) * h + d]);
      float acc = 0.0f;
      for (int k = 0; k < k_top; ++k) {
        const int eid = recv.recv_topk_idx[static_cast<std::size_t>(slot) * k_top + k];
        if (eid >= e_lo && eid < e_hi) {
          const float w = recv.recv_topk_weights[static_cast<std::size_t>(slot) * k_top + k];
          acc = fmaf(w, expert_transform(x, eid, d), acc);
        }
      }
      partial_out[static_cast<std::size_t>(slot) * h + d] = __float2bfloat16_rn(acc);
    }
  }
}

__global__ void set_int_kernel(int* dst, int val) {
  if (blockIdx.x == 0 && threadIdx.x == 0) *dst = val;
}

__global__ void fill_u8_kernel(std::uint8_t* dst, std::size_t n, std::uint8_t val) {
  const std::size_t tid = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  const std::size_t stride = static_cast<std::size_t>(gridDim.x) * blockDim.x;
  for (std::size_t i = tid; i < n; i += stride) dst[i] = val;
}

__global__ void copy_u8_kernel(std::uint8_t* dst, const std::uint8_t* src, std::size_t n) {
  const std::size_t tid = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  const std::size_t stride = static_cast<std::size_t>(gridDim.x) * blockDim.x;
  for (std::size_t i = tid; i < n; i += stride) dst[i] = src[i];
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

void gen_inputs(const minicomm::CommGroup& g, const minicomm::MoEShape& s, int r, int sc,
                int& out_T, std::vector<int>& out_topk, std::vector<float>& out_w,
                std::vector<std::uint16_t>& out_x) {
  const int ws = g.world_size, e_total = s.num_experts, e_per = e_total / ws;
  const int k_top = s.top_k, h = s.hidden_dim;
  out_T = (sc == 0) ? ((r == 0) ? 0 : std::min(1 + (r % 4), s.max_tokens))
                    : (sc == 1 ? std::min(16, s.max_tokens) : s.max_tokens);
  out_topk.assign(static_cast<std::size_t>(out_T) * k_top, 0);
  out_w.assign(static_cast<std::size_t>(out_T) * k_top, 0.0f);
  out_x.assign(static_cast<std::size_t>(out_T) * h, 0);
  for (int t = 0; t < out_T; ++t) {
    float w_sum = 0.0f;
    for (int k = 0; k < k_top; ++k) {
      int eid = (sc == 1) ? ((ws - 1) * e_per + ((t + k) % e_per))
                          : ((r * 13 + t * 7 + k * (e_total / k_top + 1)) % e_total);
      for (bool dup = true; dup;) {
        dup = false;
        for (int j = 0; j < k; ++j)
          if (out_topk[t * k_top + j] == eid) { eid = (eid + 1) % e_total; dup = true; break; }
      }
      out_topk[t * k_top + k] = eid;
      const float w = 0.05f + 0.02f * static_cast<float>((r + t + k + sc) % 11);
      out_w[t * k_top + k] = w; w_sum += w;
    }
    for (int k = 0; k < k_top; ++k) out_w[t * k_top + k] /= w_sum;
    for (int d = 0; d < h; ++d) {
      const float v = static_cast<float>(((r * 31 + t * 7 + d * 3 + sc) % 251) - 125) * 0.03125f;
      out_x[t * h + d] = bf16_to_u16(__float2bfloat16_rn(v));
    }
  }
}

void run_rank(int rank, int world_size, int gpu_offset, const std::string& uds_base,
              bool run_bench, int max_m_override) {
  minicomm::CommResources res;
  res.init(minicomm::ResourceConfig{rank, world_size, rank + gpu_offset, uds_base + "_res.sock",
                                    15000});
  const int num_experts = 256, top_k = 8, hidden_dim = run_bench ? 7168 : 1024;
  const int max_m = (max_m_override > 0) ? max_m_override : (run_bench ? 512 : 64);
  const minicomm::CommGroup g = res.group();
  const minicomm::MoEShape shape{num_experts, top_k, hidden_dim, max_m};

  cudaStream_t stream = nullptr;
  CUDA_OK(cudaStreamCreate(&stream));

  const int ctrl_id = res.alloc_buffer(sizeof(minicomm::ChannelCtrl));
  const int ctrl1_id = res.alloc_buffer(sizeof(minicomm::ChannelCtrl));
  const int src_id = res.alloc_buffer(minicomm::moe_src_tokens_bytes(g, shape));
  const int meta_id = res.alloc_buffer(minicomm::moe_dispatch_meta_bytes(g, shape));
  const int part_id = res.alloc_buffer(minicomm::moe_recv_tokens_bytes(g, shape));
  const auto ctrl = minicomm::make_peer_ctrl(g, res.buffer_mem(ctrl_id), 2);
  const auto ctrl_d1 = minicomm::make_peer_ctrl(g, res.buffer_mem(ctrl1_id), 1);
  const auto src_tokens = res.buffer_mem(src_id);
  const auto meta = res.buffer_mem(meta_id);
  const auto partial_out = res.buffer_mem(part_id);

  void *d_plan_buf = nullptr, *d_recv_tokens = nullptr, *d_out = nullptr;
  int *d_topk = nullptr, *d_num_tokens = nullptr, *d_recv_counts = nullptr, *d_recv_topk = nullptr;
  float *d_weights = nullptr, *d_recv_weights = nullptr;
  const std::size_t plan_bytes = minicomm::moe_route_plan_bytes(g, shape);
  const std::size_t recv_tok_bytes = minicomm::moe_recv_tokens_bytes(g, shape);
  const std::size_t out_bytes = minicomm::moe_src_tokens_bytes(g, shape);
  const std::size_t recv_k_elems = static_cast<std::size_t>(world_size) * max_m * top_k;
  CUDA_OK(cudaMalloc(&d_plan_buf, plan_bytes));
  CUDA_OK(cudaMalloc(&d_topk, static_cast<std::size_t>(max_m) * top_k * sizeof(int)));
  CUDA_OK(cudaMalloc(&d_weights, static_cast<std::size_t>(max_m) * top_k * sizeof(float)));
  CUDA_OK(cudaMalloc(&d_num_tokens, sizeof(int)));
  CUDA_OK(cudaMalloc(&d_recv_counts, static_cast<std::size_t>(world_size) * sizeof(int)));
  CUDA_OK(cudaMalloc(&d_recv_tokens, recv_tok_bytes));
  CUDA_OK(cudaMalloc(&d_recv_topk, recv_k_elems * sizeof(int)));
  CUDA_OK(cudaMalloc(&d_recv_weights, recv_k_elems * sizeof(float)));
  CUDA_OK(cudaMalloc(&d_out, out_bytes));
  const auto plan = minicomm::make_moe_route_plan(g, shape, d_plan_buf, plan_bytes);
  const minicomm::MoEDispatchRecv recv{d_recv_counts, d_recv_tokens, d_recv_topk, d_recv_weights};

  double max_fp32_err = 0.0;
  if (!run_bench) {
    for (int sc = 0; sc < 3; ++sc) {
      int my_T = 0;
      std::vector<int> h_topk; std::vector<float> h_w; std::vector<std::uint16_t> h_x;
      gen_inputs(g, shape, rank, sc, my_T, h_topk, h_w, h_x);
      CUDA_OK(cudaMemcpyAsync(d_num_tokens, &my_T, sizeof(int), cudaMemcpyHostToDevice, stream));
      if (my_T > 0) {
        CUDA_OK(cudaMemcpyAsync(d_topk, h_topk.data(), h_topk.size() * sizeof(int),
                                cudaMemcpyHostToDevice, stream));
        CUDA_OK(cudaMemcpyAsync(d_weights, h_w.data(), h_w.size() * sizeof(float),
                                cudaMemcpyHostToDevice, stream));
        CUDA_OK(cudaMemcpyAsync(src_tokens.ptrs[rank], h_x.data(),
                                h_x.size() * sizeof(std::uint16_t), cudaMemcpyHostToDevice,
                                stream));
      }
      CUDA_OK(cudaMemsetAsync(d_out, 0xA5, out_bytes, stream));

      minicomm::launch_moe_route_plan(g, shape, d_topk, d_num_tokens, plan, stream);
      minicomm::launch_moe_dispatch(g, ctrl, shape, src_tokens, meta, plan, d_topk, d_weights,
                                    d_num_tokens, recv, stream, kTimeoutNs);
      local_expert_reduce_kernel<<<64, 256, 0, stream>>>(
          g, shape, recv, static_cast<__nv_bfloat16*>(partial_out.ptrs[rank]));
      minicomm::launch_moe_combine(g, ctrl, shape, partial_out, plan, d_num_tokens, d_out, stream,
                                   kTimeoutNs);
      CUDA_OK(cudaGetLastError());
      CUDA_OK(cudaStreamSynchronize(stream));

      // Dual CPU Oracle: (1) bit-exact intermediate-BF16-rounding match; (2) full-FP32 max error.
      std::vector<std::uint16_t> h_out(static_cast<std::size_t>(my_T) * hidden_dim);
      if (my_T > 0) {
        CUDA_OK(cudaMemcpy(h_out.data(), d_out, h_out.size() * sizeof(std::uint16_t),
                           cudaMemcpyDeviceToHost));
      }
      const int e_per = num_experts / world_size;
      for (int t = 0; t < my_T; ++t) {
        for (int d = 0; d < hidden_dim; ++d) {
          const float x = __bfloat162float(u16_to_bf16(h_x[t * hidden_dim + d]));
          float acc_sim = 0.0f;
          float acc_fp32 = 0.0f;
          for (int dst = 0; dst < world_size; ++dst) {
            const int e_lo = dst * e_per;
            const int e_hi = e_lo + e_per;
            bool hit = false;
            float local_acc = 0.0f;
            for (int k = 0; k < top_k; ++k) {
              const int eid = h_topk[t * top_k + k];
              if (eid >= e_lo && eid < e_hi) {
                hit = true;
                const float y = expert_transform(x, eid, d);
                local_acc = std::fmaf(h_w[t * top_k + k], y, local_acc);
                acc_fp32 = std::fmaf(h_w[t * top_k + k], y, acc_fp32);
              }
            }
            if (hit) {
              acc_sim += __bfloat162float(__float2bfloat16_rn(local_acc));
            }
          }
          const std::uint16_t exp_bits = bf16_to_u16(__float2bfloat16_rn(acc_sim));
          if (h_out[t * hidden_dim + d] != exp_bits) {
            std::fprintf(stderr,
                         "[moe_combine] W=%d sc=%d rank=%d t=%d d=%d bit mismatch got=0x%04x "
                         "exp=0x%04x\n",
                         world_size, sc, rank, t, d, h_out[t * hidden_dim + d], exp_bits);
            std::exit(5);
          }
          const double err =
              std::fabs(static_cast<double>(__bfloat162float(u16_to_bf16(h_out[t * hidden_dim + d]))) -
                        static_cast<double>(acc_fp32));
          if (err > max_fp32_err) max_fp32_err = err;
        }
      }
    }

    // Frozen dynamic-T end-to-end Dispatch+Expert+Combine CUDA Graph (wrap +0) with per-round
    // snapshot verifying even rounds stay 0xA5 (T=0) and odd rounds match scenario 2 bit-exactly.
    std::vector<std::uint16_t> exp_full_out(static_cast<std::size_t>(max_m) * hidden_dim);
    CUDA_OK(cudaMemcpy(exp_full_out.data(), d_out, out_bytes, cudaMemcpyDeviceToHost));

    constexpr int kGraphRounds = 6;
    std::uint8_t* d_snaps = nullptr;
    CUDA_OK(cudaMalloc(&d_snaps, static_cast<std::size_t>(kGraphRounds) * out_bytes));

    cudaGraph_t graph = nullptr;
    cudaGraphExec_t graph_exec = nullptr;
    CUDA_OK(cudaStreamBeginCapture(stream, cudaStreamCaptureModeGlobal));
    minicomm::launch_moe_route_plan(g, shape, d_topk, d_num_tokens, plan, stream);
    minicomm::launch_moe_dispatch(g, ctrl, shape, src_tokens, meta, plan, d_topk, d_weights,
                                  d_num_tokens, recv, stream, kTimeoutNs);
    local_expert_reduce_kernel<<<64, 256, 0, stream>>>(
        g, shape, recv, static_cast<__nv_bfloat16*>(partial_out.ptrs[rank]));
    minicomm::launch_moe_combine(g, ctrl, shape, partial_out, plan, d_num_tokens, d_out, stream,
                                 kTimeoutNs);
    CUDA_OK(cudaStreamEndCapture(stream, &graph));
    CUDA_OK(cudaGraphInstantiate(&graph_exec, graph, nullptr, nullptr, 0));

    res.freeze();
    const auto wb = minicomm::wrap_stats();
    for (int i = 0; i < kGraphRounds; ++i) {
      fill_u8_kernel<<<32, 256, 0, stream>>>(static_cast<std::uint8_t*>(d_out), out_bytes, 0xA5u);
      set_int_kernel<<<1, 1, 0, stream>>>(d_num_tokens, (i & 1) ? max_m : 0);
      CUDA_OK(cudaGraphLaunch(graph_exec, stream));
      copy_u8_kernel<<<32, 256, 0, stream>>>(d_snaps + static_cast<std::size_t>(i) * out_bytes,
                                             static_cast<const std::uint8_t*>(d_out), out_bytes);
    }
    const auto wa = minicomm::wrap_stats();
    minicomm::reset_runtime_freeze_for_test();
    if (std::memcmp(&wb, &wa, sizeof(wb)) != 0) std::exit(6);
    CUDA_OK(cudaStreamSynchronize(stream));

    std::vector<std::uint8_t> h_snaps(static_cast<std::size_t>(kGraphRounds) * out_bytes);
    CUDA_OK(cudaMemcpy(h_snaps.data(), d_snaps, h_snaps.size(), cudaMemcpyDeviceToHost));
    for (int i = 0; i < kGraphRounds; ++i) {
      const std::uint8_t* snap = h_snaps.data() + static_cast<std::size_t>(i) * out_bytes;
      if ((i & 1) == 0) {
        for (std::size_t b = 0; b < out_bytes; ++b) {
          if (snap[b] != 0xA5u) std::exit(7);
        }
      } else {
        if (std::memcmp(snap, exp_full_out.data(), out_bytes) != 0) std::exit(8);
      }
    }
    cudaFree(d_snaps);
    cudaGraphExecDestroy(graph_exec);
    cudaGraphDestroy(graph);

    // Verify depth=1 even-round slot 0 reuse on Combine (slot 1 must remain 0).
    for (int r2 = 0; r2 < 2; ++r2) {
      minicomm::launch_moe_combine(g, ctrl_d1, shape, partial_out, plan, d_num_tokens, d_out,
                                   stream, kTimeoutNs);
    }
    CUDA_OK(cudaStreamSynchronize(stream));
    minicomm::ChannelCtrl h_c1{};
    CUDA_OK(cudaMemcpy(&h_c1, ctrl_d1.ptrs[rank], sizeof(h_c1), cudaMemcpyDeviceToHost));
    if (h_c1.gpu_seq.value != 2ULL) std::exit(9);
    for (int p = 0; p < world_size; ++p) {
      if (p != rank && (h_c1.ready[0][p].value != 2ULL || h_c1.ack[0][p].value != 2ULL ||
                        h_c1.ready[1][p].value != 0ULL || h_c1.ack[1][p].value != 0ULL)) {
        std::exit(10);
      }
    }

    if (rank == 0) {
      std::printf(
          "[moe_combine] PASS (W=%d M=%d, empty/hotspot/full bit-exact BF16-sim oracle, "
          "rank0_max_fp32_err=%.5f, 6x verified dynamic-T Graph + depth=1, wrap +0)\n",
          world_size, max_m, max_fp32_err);
      std::fflush(stdout);
    }
  } else {
    // End-to-end Dispatch + Combine benchmark (H=7168, K=8, E=256) with worst-rank timing.
    minicomm::Bootstrap boot;
    boot.init(rank, world_size, uds_base + "_bench.sock", 15000);
    const std::vector<int> t_list = (max_m <= 1) ? std::vector<int>{1}
                                                 : std::vector<int>{1, 8, 64, 512};
    if (rank == 0) {
      std::printf("\n=== MoE Dispatch+Combine W=%d M=%d (BF16 H=7168 K=8 E=256, %s) ===\n",
                  world_size, max_m, (max_m <= 1) ? "Decode-Fused 1-CTA" : "Multi-CTA 3-kernel");
      std::printf("%-6s | %10s | %10s | %12s | %12s\n", "T/rank", "Eager us", "Graph us",
                  "UniqRemRows", "EffRemBW");
    }
    for (int T : t_list) {
      if (T > max_m) continue;
      std::vector<int> h_topk(static_cast<std::size_t>(T) * top_k);
      std::vector<float> h_w(static_cast<std::size_t>(T) * top_k, 1.0f / top_k);
      const int e_per = num_experts / world_size;
      std::size_t uniq_remote = 0;
      for (int t = 0; t < T; ++t) {
        std::uint32_t mask = 0;
        for (int k = 0; k < top_k; ++k) {
          const int eid = (rank * 13 + t * 7 + k * 33) % num_experts;
          h_topk[t * top_k + k] = eid;
          mask |= (1u << (eid / e_per));
        }
        for (int dst = 0; dst < world_size; ++dst) {
          if (dst != rank && (mask & (1u << dst))) ++uniq_remote;
        }
      }
      CUDA_OK(cudaMemcpyAsync(d_num_tokens, &T, sizeof(int), cudaMemcpyHostToDevice, stream));
      CUDA_OK(cudaMemcpyAsync(d_topk, h_topk.data(), h_topk.size() * sizeof(int),
                              cudaMemcpyHostToDevice, stream));
      CUDA_OK(cudaMemcpyAsync(d_weights, h_w.data(), h_w.size() * sizeof(float),
                              cudaMemcpyHostToDevice, stream));
      CUDA_OK(cudaMemsetAsync(src_tokens.ptrs[rank], 0x3C,
                              static_cast<std::size_t>(T) * hidden_dim * 2u, stream));
      CUDA_OK(cudaMemsetAsync(partial_out.ptrs[rank], 0x3C, recv_tok_bytes, stream));

      const int warmup = 10, iters = (T <= 64) ? 100 : 30;
      auto run_eager = [&]() {
        minicomm::launch_moe_route_plan(g, shape, d_topk, d_num_tokens, plan, stream);
        minicomm::launch_moe_dispatch(g, ctrl, shape, src_tokens, meta, plan, d_topk, d_weights,
                                      d_num_tokens, recv, stream, kTimeoutNs);
        minicomm::launch_moe_combine(g, ctrl, shape, partial_out, plan, d_num_tokens, d_out, stream,
                                     kTimeoutNs);
      };
      for (int i = 0; i < warmup; ++i) run_eager();
      CUDA_OK(cudaStreamSynchronize(stream));
      boot.barrier();
      const auto t0 = std::chrono::steady_clock::now();
      for (int i = 0; i < iters; ++i) run_eager();
      CUDA_OK(cudaStreamSynchronize(stream));
      const double my_eager =
          std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t0).count() /
          iters;

      cudaGraph_t bg = nullptr; cudaGraphExec_t bge = nullptr;
      CUDA_OK(cudaStreamBeginCapture(stream, cudaStreamCaptureModeGlobal));
      run_eager();
      CUDA_OK(cudaStreamEndCapture(stream, &bg));
      CUDA_OK(cudaGraphInstantiate(&bge, bg, nullptr, nullptr, 0));
      for (int i = 0; i < warmup; ++i) CUDA_OK(cudaGraphLaunch(bge, stream));
      CUDA_OK(cudaStreamSynchronize(stream));
      boot.barrier();
      const auto g0 = std::chrono::steady_clock::now();
      for (int i = 0; i < iters; ++i) CUDA_OK(cudaGraphLaunch(bge, stream));
      CUDA_OK(cudaStreamSynchronize(stream));
      const double my_graph =
          std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - g0).count() /
          iters;
      CUDA_OK(cudaGraphExecDestroy(bge)); CUDA_OK(cudaGraphDestroy(bg));

      double all_e[minicomm::kMaxRanks]{}, all_g[minicomm::kMaxRanks]{};
      boot.allgather(&my_eager, all_e, sizeof(double));
      boot.allgather(&my_graph, all_g, sizeof(double));
      double worst_e = 0.0, worst_g = 0.0;
      for (int r = 0; r < world_size; ++r) {
        worst_e = std::max(worst_e, all_e[r]);
        worst_g = std::max(worst_g, all_g[r]);
      }

      const double eff_gb =
          2.0 * static_cast<double>(uniq_remote) * static_cast<double>(hidden_dim * 2) / 1e9;
      if (rank == 0) {
        std::printf("%-6d | %7.2f us | %7.2f us | %12zu | %9.1f GB/s\n", T, worst_e, worst_g,
                    uniq_remote, eff_gb / (worst_g * 1e-6));
        std::fflush(stdout);
      }
    }
    boot.close();
  }

  cudaFree(d_out); cudaFree(d_recv_weights); cudaFree(d_recv_topk); cudaFree(d_recv_tokens);
  cudaFree(d_recv_counts); cudaFree(d_num_tokens); cudaFree(d_weights); cudaFree(d_topk);
  cudaFree(d_plan_buf); cudaStreamDestroy(stream); res.destroy();
  std::exit(0);
}

int run_combine_death_test() {
  const pid_t pid = ::fork();
  if (pid < 0) return 1;
  if (pid == 0) {
    alignas(128) std::uint8_t c0[sizeof(minicomm::ChannelCtrl)]{};
    alignas(128) std::uint8_t c1[sizeof(minicomm::ChannelCtrl)]{};
    alignas(16) std::uint8_t pbuf[4096]{}, plbuf[256]{};
    const minicomm::CommGroup g{0, 2};
    const minicomm::MoEShape sh{4, 1, 8, 2};
    minicomm::PeerCtrl ctrl{{reinterpret_cast<minicomm::ChannelCtrl*>(c0),
                             reinterpret_cast<minicomm::ChannelCtrl*>(c1)},
                            sizeof(minicomm::ChannelCtrl), 2};
    minicomm::PeerMem pm{{pbuf, pbuf + 2048}, 2048};
    minicomm::MoERoutePlan pl{nullptr, nullptr, reinterpret_cast<int*>(plbuf)};
    // local_out overlaps peer 1's ctrl block -> must abort!
    minicomm::launch_moe_combine(g, ctrl, sh, pm, pl, reinterpret_cast<int*>(plbuf + 128), c1,
                                 nullptr);
    std::exit(0);
  }
  int st = 0;
  return (::waitpid(pid, &st, 0) < 0 || !WIFSIGNALED(st) || WTERMSIG(st) != SIGABRT) ? 1 : 0;
}

int run_world(int world_size, int gpu_offset, bool run_bench, int max_m_override) {
  const std::string uds_base = "/tmp/minicomm_moe_comb_" +
                               std::to_string(static_cast<long>(::getpid())) + "_w" +
                               std::to_string(world_size) + "_m" + std::to_string(max_m_override);
  pid_t pids[minicomm::kMaxRanks]{};
  for (int r = 0; r < world_size; ++r) {
    const pid_t pid = ::fork();
    if (pid < 0) return 1;
    if (pid == 0) run_rank(r, world_size, gpu_offset, uds_base, run_bench, max_m_override);
    pids[r] = pid;
  }
  int fails = 0;
  for (int r = 0; r < world_size; ++r) {
    int st = 0;
    if (::waitpid(pids[r], &st, 0) < 0 || !WIFEXITED(st) || WEXITSTATUS(st) != 0) {
      std::fprintf(stderr, "[moe_combine] W=%d M=%d rank %d failed (status=0x%x)\n", world_size,
                   max_m_override, r, st);
      ++fails;
    }
  }
  return fails;
}

}  // namespace

int main(int argc, char** argv) {
  int max_w = 2, gpu_offset = 0, max_m_override = 0;
  bool run_bench = false, run_abort = true;
  for (int i = 1; i < argc; ++i) {
    if (std::strcmp(argv[i], "--bench") == 0) run_bench = true;
    else if (std::strcmp(argv[i], "--no-abort-tests") == 0) run_abort = false;
    else if (std::strcmp(argv[i], "--gpu-offset") == 0 && i + 1 < argc) gpu_offset = std::atoi(argv[++i]);
    else if (std::strcmp(argv[i], "--max-m") == 0 && i + 1 < argc) max_m_override = std::atoi(argv[++i]);
    else max_w = std::atoi(argv[i]);
  }
  if (max_w < 1 || max_w > minicomm::kMaxRanks || gpu_offset < 0 ||
      gpu_offset > minicomm::kMaxRanks - max_w) return 1;
  int fails = 0;
  if (run_bench) {
    fails += run_world(max_w, gpu_offset, true, max_m_override);
  } else {
    if (run_abort) fails += run_combine_death_test();
    const int ws_list[] = {1, 2, 4, 8};
    for (int w : ws_list) {
      if (w > max_w) break;
      fails += run_world(w, gpu_offset, false, 1);
      if (w == 2) fails += run_world(w, gpu_offset, false, 2);
      fails += run_world(w, gpu_offset, false, 64);
    }
  }
  return fails == 0 ? 0 : 1;
}
