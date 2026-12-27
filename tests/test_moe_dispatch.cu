#include "minicomm/moe.cuh"
#include "minicomm/resources.hpp"

#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <sys/wait.h>
#include <unistd.h>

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
      std::fprintf(stderr, "[moe_dispatch] CUDA failed at line %d\n", __LINE__);   \
      std::exit(2);                                                                \
    }                                                                              \
  } while (0)

std::uint16_t expected_bf16_bits(int src_rank, int tok, int dim, int salt) {
  const float v = static_cast<float>(((src_rank * 31 + tok * 7 + dim * 3 + salt) % 251) - 125) *
                  0.03125f;
  const __nv_bfloat16 b = __float2bfloat16(v);
  std::uint16_t bits = 0;
  std::memcpy(&bits, &b, sizeof(bits));
  return bits;
}

float expected_weight(int src_rank, int tok, int k, int salt) {
  return 0.05f + 0.01f * static_cast<float>((src_rank + tok + k + salt) % 17);
}

// Deterministic routing generator covering empty rank, hot-spot rank, and multi-expert same-rank.
void gen_rank_inputs(const minicomm::CommGroup& g, const minicomm::MoEShape& s, int r, int scenario,
                     int& out_T, std::vector<int>& out_topk, std::vector<float>& out_w,
                     std::vector<std::uint16_t>& out_x) {
  const int ws = g.world_size;
  const int e_total = s.num_experts;
  const int e_per = e_total / ws;
  const int k_top = s.top_k;
  const int h = s.hidden_dim;

  if (scenario == 0) {
    // Empty rank 0 (T=0), others have T=1..8
    out_T = (r == 0) ? 0 : (1 + (r % 4));
  } else if (scenario == 1) {
    // Hot-spot: every rank sends all tokens to rank (ws-1) with multiple distinct experts on it
    out_T = 16;
  } else {
    // Full mixed T=64 (or M) with cross-rank + same-rank multi-expert dedup
    out_T = s.max_tokens;
  }

  out_topk.assign(static_cast<std::size_t>(out_T) * k_top, 0);
  out_w.assign(static_cast<std::size_t>(out_T) * k_top, 0.0f);
  out_x.assign(static_cast<std::size_t>(out_T) * h, 0);

  for (int t = 0; t < out_T; ++t) {
    for (int k = 0; k < k_top; ++k) {
      int eid = 0;
      if (scenario == 1) {
        eid = (ws - 1) * e_per + ((t + k) % e_per);
      } else {
        eid = (r * 13 + t * 7 + k * (e_total / k_top + 1)) % e_total;
        // Guarantee distinct expert IDs within token t.
        bool dup = true;
        while (dup) {
          dup = false;
          for (int j = 0; j < k; ++j) {
            if (out_topk[t * k_top + j] == eid) {
              eid = (eid + 1) % e_total;
              dup = true;
              break;
            }
          }
        }
      }
      out_topk[t * k_top + k] = eid;
      out_w[t * k_top + k] = expected_weight(r, t, k, scenario);
    }
    for (int d = 0; d < h; ++d) {
      out_x[t * h + d] = expected_bf16_bits(r, t, d, scenario);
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

__global__ void snapshot_round_kernel(const int* recv_counts, const std::uint16_t* recv_tokens,
                                      int ws, int max_m, int h, int round_idx,
                                      int* out_round_counts, std::uint32_t* out_round_checksum) {
  if (blockIdx.x != 0) return;
  if (static_cast<int>(threadIdx.x) < ws) {
    out_round_counts[round_idx * ws + threadIdx.x] = recv_counts[threadIdx.x];
  }
  if (threadIdx.x == 0) {
    std::uint32_t sum = 0u;
    for (int src = 0; src < ws; ++src) {
      const int cnt = recv_counts[src];
      for (int i = 0; i < cnt; ++i) {
        const std::size_t base = (static_cast<std::size_t>(src) * max_m + i) * h;
        sum += recv_tokens[base] + recv_tokens[base + h - 1];
      }
    }
    out_round_checksum[round_idx] = sum;
  }
}

void run_rank(int rank, int world_size, const std::string& uds_path) {
  minicomm::CommResources res;
  res.init(minicomm::ResourceConfig{rank, world_size, rank, uds_path, 15000});

  const int num_experts = 256;
  const int top_k = 8;
  const int hidden_dim = 1024;  // 2048 B/row (16B aligned), fast full element-by-element verify
  const int max_m = 64;
  const minicomm::CommGroup g = res.group();
  const minicomm::MoEShape shape{num_experts, top_k, hidden_dim, max_m};

  cudaStream_t stream = nullptr;
  CUDA_OK(cudaStreamCreate(&stream));

  const int ctrl_id = res.alloc_buffer(sizeof(minicomm::ChannelCtrl));
  const int ctrl1_id = res.alloc_buffer(sizeof(minicomm::ChannelCtrl));
  const int src_id = res.alloc_buffer(minicomm::moe_src_tokens_bytes(g, shape));
  const int meta_id = res.alloc_buffer(minicomm::moe_dispatch_meta_bytes(g, shape));
  const auto ctrl = minicomm::make_peer_ctrl(g, res.buffer_mem(ctrl_id), 2);
  const auto ctrl_d1 = minicomm::make_peer_ctrl(g, res.buffer_mem(ctrl1_id), 1);
  const auto src_tokens = res.buffer_mem(src_id);
  const auto meta = res.buffer_mem(meta_id);

  void* d_plan_buf = nullptr;
  int* d_topk = nullptr;
  float* d_weights = nullptr;
  int* d_num_tokens = nullptr;
  int* d_recv_counts = nullptr;
  void* d_recv_tokens = nullptr;
  int* d_recv_topk = nullptr;
  float* d_recv_weights = nullptr;

  const std::size_t plan_bytes = minicomm::moe_route_plan_bytes(g, shape);
  const std::size_t recv_tok_bytes = minicomm::moe_recv_tokens_bytes(g, shape);
  const std::size_t recv_k_elems = static_cast<std::size_t>(world_size) * max_m * top_k;
  CUDA_OK(cudaMalloc(&d_plan_buf, plan_bytes));
  CUDA_OK(cudaMalloc(&d_topk, static_cast<std::size_t>(max_m) * top_k * sizeof(int)));
  CUDA_OK(cudaMalloc(&d_weights, static_cast<std::size_t>(max_m) * top_k * sizeof(float)));
  CUDA_OK(cudaMalloc(&d_num_tokens, sizeof(int)));
  CUDA_OK(cudaMalloc(&d_recv_counts, static_cast<std::size_t>(world_size) * sizeof(int)));
  CUDA_OK(cudaMalloc(&d_recv_tokens, recv_tok_bytes));
  CUDA_OK(cudaMalloc(&d_recv_topk, recv_k_elems * sizeof(int)));
  CUDA_OK(cudaMalloc(&d_recv_weights, recv_k_elems * sizeof(float)));

  const auto plan = minicomm::make_moe_route_plan(g, shape, d_plan_buf, plan_bytes);
  const minicomm::MoEDispatchRecv recv{d_recv_counts, d_recv_tokens, d_recv_topk, d_recv_weights};

  // Run 3 scenarios: 0=empty rank 0, 1=hot-spot all->last rank (8-to-1 dedup), 2=full M=64 mixed.
  for (int sc = 0; sc < 3; ++sc) {
    int my_T = 0;
    std::vector<int> h_topk;
    std::vector<float> h_w;
    std::vector<std::uint16_t> h_x;
    gen_rank_inputs(g, shape, rank, sc, my_T, h_topk, h_w, h_x);

    CUDA_OK(cudaMemcpyAsync(d_num_tokens, &my_T, sizeof(int), cudaMemcpyHostToDevice, stream));
    if (my_T > 0) {
      CUDA_OK(cudaMemcpyAsync(d_topk, h_topk.data(), h_topk.size() * sizeof(int),
                              cudaMemcpyHostToDevice, stream));
      CUDA_OK(cudaMemcpyAsync(d_weights, h_w.data(), h_w.size() * sizeof(float),
                              cudaMemcpyHostToDevice, stream));
      CUDA_OK(cudaMemcpyAsync(src_tokens.ptrs[rank], h_x.data(),
                              h_x.size() * sizeof(std::uint16_t), cudaMemcpyHostToDevice, stream));
    }
    CUDA_OK(cudaMemsetAsync(d_recv_tokens, 0xA5, recv_tok_bytes, stream));

    minicomm::launch_moe_route_plan(g, shape, d_topk, d_num_tokens, plan, stream);
    minicomm::launch_moe_dispatch(g, ctrl, shape, src_tokens, meta, plan, d_topk, d_weights,
                                  d_num_tokens, recv, stream, kTimeoutNs);
    CUDA_OK(cudaGetLastError());
    CUDA_OK(cudaStreamSynchronize(stream));

    // Independent CPU verification against deterministic inputs from EVERY src rank.
    std::vector<int> h_rc(world_size);
    std::vector<std::uint16_t> h_rt(static_cast<std::size_t>(world_size) * max_m * hidden_dim);
    std::vector<int> h_rtk(recv_k_elems);
    std::vector<float> h_rw(recv_k_elems);
    CUDA_OK(cudaMemcpy(h_rc.data(), d_recv_counts, world_size * sizeof(int),
                       cudaMemcpyDeviceToHost));
    CUDA_OK(cudaMemcpy(h_rt.data(), d_recv_tokens, recv_tok_bytes, cudaMemcpyDeviceToHost));
    CUDA_OK(cudaMemcpy(h_rtk.data(), d_recv_topk, recv_k_elems * sizeof(int),
                       cudaMemcpyDeviceToHost));
    CUDA_OK(cudaMemcpy(h_rw.data(), d_recv_weights, recv_k_elems * sizeof(float),
                       cudaMemcpyDeviceToHost));

    const int e_per = num_experts / world_size;
    for (int src = 0; src < world_size; ++src) {
      int src_T = 0;
      std::vector<int> s_topk;
      std::vector<float> s_w;
      std::vector<std::uint16_t> s_x;
      gen_rank_inputs(g, shape, src, sc, src_T, s_topk, s_w, s_x);

      // Compute expected unique token list from `src` to `rank`.
      std::vector<int> exp_toks;
      for (int t = 0; t < src_T; ++t) {
        bool hit = false;
        for (int k = 0; k < top_k; ++k) {
          if (s_topk[t * top_k + k] / e_per == rank) hit = true;
        }
        if (hit) exp_toks.push_back(t);
      }
      if (h_rc[src] != static_cast<int>(exp_toks.size())) {
        std::fprintf(stderr, "[moe_dispatch] W=%d sc=%d rank=%d src=%d count got=%d exp=%zu\n",
                     world_size, sc, rank, src, h_rc[src], exp_toks.size());
        std::exit(4);
      }
      // Match each received slot to its unique source token via topk_idx fingerprint.
      std::vector<std::uint8_t> matched(exp_toks.size(), 0);
      for (int i = 0; i < h_rc[src]; ++i) {
        const std::size_t slot = static_cast<std::size_t>(src) * max_m + i;
        int found = -1;
        for (std::size_t u = 0; u < exp_toks.size(); ++u) {
          if (matched[u]) continue;
          const int t = exp_toks[u];
          bool eq = true;
          for (int k = 0; k < top_k; ++k) {
            if (h_rtk[slot * top_k + k] != s_topk[t * top_k + k] ||
                h_rw[slot * top_k + k] != s_w[t * top_k + k]) {
              eq = false;
              break;
            }
          }
          if (eq) {
            for (int d = 0; d < hidden_dim; ++d) {
              if (h_rt[slot * hidden_dim + d] != s_x[t * hidden_dim + d]) {
                eq = false;
                break;
              }
            }
          }
          if (eq) {
            found = static_cast<int>(u);
            break;
          }
        }
        if (found < 0) {
          std::fprintf(stderr, "[moe_dispatch] W=%d sc=%d rank=%d src=%d slot=%d MISMATCH\n",
                       world_size, sc, rank, src, i);
          std::exit(5);
        }
        matched[found] = 1;
      }
    }
  }

  // Frozen dynamic-T CUDA Graph replay (10 alternating T=0 / T=max_m rounds) with per-round
  // canary reset + device snapshot of per-source counts & payload checksum (wrap_stats +0).
  // Capture expected counts & checksum from scenario 2 (currently loaded in d_topk/src_tokens).
  std::vector<int> exp_full_rc(world_size);
  std::uint32_t exp_full_cksum = 0u;
  {
    std::vector<std::uint16_t> h_rt(static_cast<std::size_t>(world_size) * max_m * hidden_dim);
    CUDA_OK(cudaMemcpy(exp_full_rc.data(), d_recv_counts, world_size * sizeof(int),
                       cudaMemcpyDeviceToHost));
    CUDA_OK(cudaMemcpy(h_rt.data(), d_recv_tokens, recv_tok_bytes, cudaMemcpyDeviceToHost));
    for (int src = 0; src < world_size; ++src) {
      for (int i = 0; i < exp_full_rc[src]; ++i) {
        const std::size_t base = (static_cast<std::size_t>(src) * max_m + i) * hidden_dim;
        exp_full_cksum += h_rt[base] + h_rt[base + hidden_dim - 1];
      }
    }
  }

  constexpr int kGraphRounds = 10;
  int* d_round_counts = nullptr;
  std::uint32_t* d_round_cksum = nullptr;
  CUDA_OK(cudaMalloc(&d_round_counts, static_cast<std::size_t>(kGraphRounds) * world_size * sizeof(int)));
  CUDA_OK(cudaMalloc(&d_round_cksum, static_cast<std::size_t>(kGraphRounds) * sizeof(std::uint32_t)));

  cudaGraph_t graph = nullptr;
  cudaGraphExec_t graph_exec = nullptr;
  CUDA_OK(cudaStreamBeginCapture(stream, cudaStreamCaptureModeGlobal));
  minicomm::launch_moe_route_plan(g, shape, d_topk, d_num_tokens, plan, stream);
  minicomm::launch_moe_dispatch(g, ctrl, shape, src_tokens, meta, plan, d_topk, d_weights,
                                d_num_tokens, recv, stream, kTimeoutNs);
  CUDA_OK(cudaStreamEndCapture(stream, &graph));
  CUDA_OK(cudaGraphInstantiate(&graph_exec, graph, nullptr, nullptr, 0));

  res.freeze();
  const auto wb = minicomm::wrap_stats();
  for (int i = 0; i < kGraphRounds; ++i) {
    fill_u8_kernel<<<32, 256, 0, stream>>>(static_cast<std::uint8_t*>(d_recv_tokens),
                                           recv_tok_bytes, 0xA5u);
    set_int_kernel<<<1, 1, 0, stream>>>(d_num_tokens, (i & 1) ? max_m : 0);
    CUDA_OK(cudaGraphLaunch(graph_exec, stream));
    snapshot_round_kernel<<<1, 32, 0, stream>>>(
        d_recv_counts, static_cast<const std::uint16_t*>(d_recv_tokens), world_size, max_m,
        hidden_dim, i, d_round_counts, d_round_cksum);
  }
  const auto wa = minicomm::wrap_stats();
  minicomm::reset_runtime_freeze_for_test();
  if (std::memcmp(&wb, &wa, sizeof(wb)) != 0) std::exit(6);
  CUDA_OK(cudaStreamSynchronize(stream));

  std::vector<int> h_round_rc(static_cast<std::size_t>(kGraphRounds) * world_size);
  std::vector<std::uint32_t> h_round_cksum(kGraphRounds);
  CUDA_OK(cudaMemcpy(h_round_rc.data(), d_round_counts, h_round_rc.size() * sizeof(int),
                     cudaMemcpyDeviceToHost));
  CUDA_OK(cudaMemcpy(h_round_cksum.data(), d_round_cksum,
                     h_round_cksum.size() * sizeof(std::uint32_t), cudaMemcpyDeviceToHost));
  for (int i = 0; i < kGraphRounds; ++i) {
    const bool is_full = (i & 1) != 0;
    for (int src = 0; src < world_size; ++src) {
      const int exp_c = is_full ? exp_full_rc[src] : 0;
      if (h_round_rc[i * world_size + src] != exp_c) std::exit(7);
    }
    const std::uint32_t exp_sum = is_full ? exp_full_cksum : 0u;
    if (h_round_cksum[i] != exp_sum) std::exit(8);
  }

  // Verify depth=1 even-round slot 0 reuse: run 2 rounds on `ctrl_d1`, assert slot 1 untouched.
  for (int r2 = 0; r2 < 2; ++r2) {
    minicomm::launch_moe_route_plan(g, shape, d_topk, d_num_tokens, plan, stream);
    minicomm::launch_moe_dispatch(g, ctrl_d1, shape, src_tokens, meta, plan, d_topk, d_weights,
                                  d_num_tokens, recv, stream, kTimeoutNs);
  }
  CUDA_OK(cudaStreamSynchronize(stream));
  minicomm::ChannelCtrl h_c1{};
  CUDA_OK(cudaMemcpy(&h_c1, ctrl_d1.ptrs[rank], sizeof(h_c1), cudaMemcpyDeviceToHost));
  if (h_c1.gpu_seq.value != 2ULL) std::exit(9);
  for (int p = 0; p < world_size; ++p) {
    if (p == rank) continue;
    if (h_c1.ready[0][p].value != 2ULL || h_c1.ack[0][p].value != 2ULL ||
        h_c1.ready[1][p].value != 0ULL || h_c1.ack[1][p].value != 0ULL) {
      std::exit(10);
    }
  }

  cudaFree(d_round_cksum);
  cudaFree(d_round_counts);

  cudaGraphExecDestroy(graph_exec);
  cudaGraphDestroy(graph);
  cudaFree(d_recv_weights);
  cudaFree(d_recv_topk);
  cudaFree(d_recv_tokens);
  cudaFree(d_recv_counts);
  cudaFree(d_num_tokens);
  cudaFree(d_weights);
  cudaFree(d_topk);
  cudaFree(d_plan_buf);
  cudaStreamDestroy(stream);
  res.destroy();

  if (rank == 0) {
    std::printf(
        "[moe_dispatch] PASS (W=%d, empty/hotspot/full-dedup CPU oracle + 10x frozen dynamic-T "
        "Graph, wrap +0)\n",
        world_size);
    std::fflush(stdout);
  }
  std::exit(0);
}

int run_world(int world_size) {
  const std::string uds = "/tmp/minicomm_moe_disp_" +
                          std::to_string(static_cast<long>(::getpid())) + "_w" +
                          std::to_string(world_size) + ".sock";
  pid_t pids[minicomm::kMaxRanks]{};
  for (int r = 0; r < world_size; ++r) {
    const pid_t pid = ::fork();
    if (pid < 0) return 1;
    if (pid == 0) run_rank(r, world_size, uds);
    pids[r] = pid;
  }
  int fails = 0;
  for (int r = 0; r < world_size; ++r) {
    int st = 0;
    if (::waitpid(pids[r], &st, 0) < 0 || !WIFEXITED(st) || WEXITSTATUS(st) != 0) {
      std::fprintf(stderr, "[moe_dispatch] W=%d rank %d failed (status=0x%x)\n", world_size, r, st);
      ++fails;
    }
  }
  return fails;
}

int run_invalid_arg_death_tests() {
  const auto expect_abort = [](const char* label, auto fn) -> int {
    const pid_t pid = ::fork();
    if (pid < 0) return 1;
    if (pid == 0) {
      fn();
      std::exit(0);
    }
    int st = 0;
    if (::waitpid(pid, &st, 0) < 0 || !WIFSIGNALED(st) || WTERMSIG(st) != SIGABRT) {
      std::fprintf(stderr, "[moe_dispatch] death test %s FAILED (status=0x%x)\n", label, st);
      return 1;
    }
    return 0;
  };
  alignas(128) std::uint8_t dummy_c0[sizeof(minicomm::ChannelCtrl)]{};
  alignas(128) std::uint8_t dummy_c1[sizeof(minicomm::ChannelCtrl)]{};
  alignas(16) std::uint8_t dummy_s[4096]{}, dummy_m[4096]{}, dummy_o[8192]{};
  const minicomm::CommGroup g{0, 2};
  const minicomm::MoEShape sh{4, 1, 8, 2};
  minicomm::PeerCtrl bad_ctrl{};
  bad_ctrl.ptrs[0] = reinterpret_cast<minicomm::ChannelCtrl*>(dummy_c0 + 4);  // misaligned 4B
  bad_ctrl.ptrs[1] = reinterpret_cast<minicomm::ChannelCtrl*>(dummy_c1);
  bad_ctrl.bytes = sizeof(minicomm::ChannelCtrl);
  bad_ctrl.depth = 2;
  minicomm::PeerCtrl good_ctrl{};
  good_ctrl.ptrs[0] = reinterpret_cast<minicomm::ChannelCtrl*>(dummy_c0);
  good_ctrl.ptrs[1] = reinterpret_cast<minicomm::ChannelCtrl*>(dummy_c1);
  good_ctrl.bytes = sizeof(minicomm::ChannelCtrl);
  good_ctrl.depth = 2;
  minicomm::PeerMem sm{{dummy_s, dummy_s + 2048}, 2048};
  minicomm::PeerMem mm{{dummy_m, dummy_m + 2048}, 2048};
  minicomm::MoERoutePlan pl{reinterpret_cast<int*>(dummy_o), reinterpret_cast<int*>(dummy_o + 64),
                            reinterpret_cast<int*>(dummy_o + 128)};
  minicomm::MoEDispatchRecv rc{reinterpret_cast<int*>(dummy_o + 256), dummy_o + 512,
                               reinterpret_cast<int*>(dummy_o + 1024),
                               reinterpret_cast<float*>(dummy_o + 1536)};
  int fails = 0;
  fails += expect_abort("misaligned_PeerCtrl", [&]() {
    minicomm::launch_moe_dispatch(g, bad_ctrl, sh, sm, mm, pl, reinterpret_cast<int*>(dummy_o),
                                  reinterpret_cast<float*>(dummy_o),
                                  reinterpret_cast<int*>(dummy_o), rc, nullptr);
  });
  fails += expect_abort("recv_overlaps_peer_ctrl", [&]() {
    minicomm::MoEDispatchRecv bad_rc = rc;
    bad_rc.recv_counts = reinterpret_cast<int*>(dummy_c1);  // overlaps peer 1 ctrl!
    minicomm::launch_moe_dispatch(g, good_ctrl, sh, sm, mm, pl, reinterpret_cast<int*>(dummy_o),
                                  reinterpret_cast<float*>(dummy_o),
                                  reinterpret_cast<int*>(dummy_o), bad_rc, nullptr);
  });
  fails += expect_abort("misaligned_topk", [&]() {
    minicomm::launch_moe_dispatch(g, good_ctrl, sh, sm, mm, pl,
                                  reinterpret_cast<const int*>(dummy_o + 1),
                                  reinterpret_cast<float*>(dummy_o),
                                  reinterpret_cast<int*>(dummy_o), rc, nullptr);
  });
  return fails;
}

}  // namespace

int main(int argc, char** argv) {
  int max_w = 2;
  bool run_abort = true;
  for (int i = 1; i < argc; ++i) {
    if (std::strcmp(argv[i], "--no-abort-tests") == 0) {
      run_abort = false;
    } else {
      max_w = std::atoi(argv[i]);
    }
  }
  int fails = 0;
  if (run_abort) fails += run_invalid_arg_death_tests();
  fails += run_world(1);
  if (max_w >= 2) fails += run_world(2);
  if (max_w >= 4) fails += run_world(4);
  if (max_w >= 8) fails += run_world(8);
  return fails == 0 ? 0 : 1;
}
