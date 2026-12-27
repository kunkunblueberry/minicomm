#include "minicomm/moe.cuh"
#include "minicomm/resources.hpp"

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

__global__ void set_int_kernel(int* dst, int val) {
  if (blockIdx.x == 0 && threadIdx.x == 0) *dst = val;
}

#define CUDA_OK(expr)                                                          \
  do {                                                                         \
    if ((expr) != cudaSuccess) {                                               \
      std::fprintf(stderr, "[moe_meta] CUDA failed at line %d\n", __LINE__);   \
      std::exit(2);                                                            \
    }                                                                          \
  } while (0)

// Independent CPU oracle: verifies exact unique (token -> dst) counts, bijection between
// `send_token_idx[dst*M + slot]` and `token_dst_slot[t*W + dst]`, and zero duplicates per dst.
void verify_plan_cpu(const minicomm::CommGroup& g, const minicomm::MoEShape& s, int num_tokens,
                     const std::vector<int>& h_topk, const std::vector<int>& h_counts,
                     const std::vector<int>& h_send_idx, const std::vector<int>& h_tok_slot,
                     const char* label) {
  const int ws = g.world_size;
  const int k_top = s.top_k;
  const int e_per_rank = s.num_experts / ws;
  const int max_m = s.max_tokens;

  std::vector<int> exp_counts(ws, 0);
  std::vector<std::uint8_t> exp_present(static_cast<std::size_t>(num_tokens) * ws, 0);
  for (int t = 0; t < num_tokens; ++t) {
    for (int k = 0; k < k_top; ++k) {
      const int dst = h_topk[t * k_top + k] / e_per_rank;
      if (!exp_present[t * ws + dst]) {
        exp_present[t * ws + dst] = 1;
        exp_counts[dst]++;
      }
    }
  }

  for (int dst = 0; dst < ws; ++dst) {
    if (h_counts[dst] != exp_counts[dst]) {
      std::fprintf(stderr, "[moe_meta] %s FAIL count dst=%d got=%d exp=%d\n", label, dst,
                   h_counts[dst], exp_counts[dst]);
      std::exit(3);
    }
    std::vector<std::uint8_t> seen_tok(num_tokens, 0);
    for (int i = 0; i < h_counts[dst]; ++i) {
      const int t = h_send_idx[dst * max_m + i];
      if (t < 0 || t >= num_tokens || seen_tok[t] || !exp_present[t * ws + dst]) {
        std::fprintf(stderr, "[moe_meta] %s FAIL send_idx dst=%d i=%d t=%d\n", label, dst, i, t);
        std::exit(3);
      }
      seen_tok[t] = 1;
      if (h_tok_slot[t * ws + dst] != i) {
        std::fprintf(stderr, "[moe_meta] %s FAIL bijection dst=%d t=%d slot=%d exp=%d\n", label,
                     dst, t, h_tok_slot[t * ws + dst], i);
        std::exit(3);
      }
    }
  }
  for (int t = 0; t < num_tokens; ++t) {
    for (int dst = 0; dst < ws; ++dst) {
      if (!exp_present[t * ws + dst] && h_tok_slot[t * ws + dst] != -1) {
        std::fprintf(stderr, "[moe_meta] %s FAIL absent slot t=%d dst=%d got=%d\n", label, t, dst,
                     h_tok_slot[t * ws + dst]);
        std::exit(3);
      }
    }
  }
}

void run_case(const minicomm::CommGroup& g, const minicomm::MoEShape& s, int num_tokens,
              const std::vector<int>& h_topk, int* d_topk, int* d_num_tokens,
              const minicomm::MoERoutePlan& plan, cudaStream_t stream, const char* label) {
  CUDA_OK(cudaMemcpyAsync(d_num_tokens, &num_tokens, sizeof(int), cudaMemcpyHostToDevice, stream));
  if (num_tokens > 0) {
    CUDA_OK(cudaMemcpyAsync(d_topk, h_topk.data(), h_topk.size() * sizeof(int),
                            cudaMemcpyHostToDevice, stream));
  }
  minicomm::launch_moe_route_plan(g, s, d_topk, d_num_tokens, plan, stream);
  CUDA_OK(cudaGetLastError());
  CUDA_OK(cudaStreamSynchronize(stream));

  const int ws = g.world_size;
  const int max_m = s.max_tokens;
  std::vector<int> h_counts(ws);
  std::vector<int> h_send_idx(ws * max_m);
  std::vector<int> h_tok_slot(max_m * ws);
  CUDA_OK(cudaMemcpy(h_counts.data(), plan.send_counts, ws * sizeof(int), cudaMemcpyDeviceToHost));
  CUDA_OK(cudaMemcpy(h_send_idx.data(), plan.send_token_idx, ws * max_m * sizeof(int),
                     cudaMemcpyDeviceToHost));
  CUDA_OK(cudaMemcpy(h_tok_slot.data(), plan.token_dst_slot, max_m * ws * sizeof(int),
                     cudaMemcpyDeviceToHost));
  verify_plan_cpu(g, s, num_tokens, h_topk, h_counts, h_send_idx, h_tok_slot, label);
}

int run_trap_test(const char* name, int bad_num_tokens, const std::vector<int>& bad_topk) {
  const pid_t pid = ::fork();
  if (pid < 0) return 1;
  if (pid == 0) {
    const minicomm::CommGroup g{0, 8};
    const minicomm::MoEShape s{256, 8, 7168, 64};
    cudaStream_t stream = nullptr;
    int* d_topk = nullptr;
    int* d_num = nullptr;
    void* d_plan = nullptr;
    // Allocate extra backing capacity (68 tokens) & prefill valid distinct experts so T=65
    // traps strictly on the T > M check rather than expert OOB or illegal memory access.
    constexpr int kBackingTokens = 68;
    const std::size_t plan_bytes =
        minicomm::moe_route_plan_bytes(g, minicomm::MoEShape{256, 8, 7168, kBackingTokens});
    if (cudaStreamCreate(&stream) != cudaSuccess ||
        cudaMalloc(&d_topk, kBackingTokens * 8 * sizeof(int)) != cudaSuccess ||
        cudaMalloc(&d_num, sizeof(int)) != cudaSuccess ||
        cudaMalloc(&d_plan, plan_bytes) != cudaSuccess) {
      std::exit(2);
    }
    std::vector<int> init_topk(kBackingTokens * 8);
    for (int t = 0; t < kBackingTokens; ++t) {
      for (int k = 0; k < 8; ++k) init_topk[t * 8 + k] = k;
    }
    const auto plan = minicomm::make_moe_route_plan(g, s, d_plan, plan_bytes);
    if (cudaMemcpy(d_num, &bad_num_tokens, sizeof(int), cudaMemcpyHostToDevice) != cudaSuccess ||
        cudaMemcpy(d_topk, init_topk.data(), init_topk.size() * sizeof(int),
                   cudaMemcpyHostToDevice) != cudaSuccess ||
        (!bad_topk.empty() &&
         cudaMemcpy(d_topk, bad_topk.data(), bad_topk.size() * sizeof(int),
                    cudaMemcpyHostToDevice) != cudaSuccess)) {
      std::exit(2);
    }
    minicomm::launch_moe_route_plan(g, s, d_topk, d_num, plan, stream);
    const cudaError_t err = cudaStreamSynchronize(stream);
    if (err != cudaErrorLaunchFailure) {
      std::fprintf(stderr, "[moe_meta] trap %s got err=%d (%s), expected cudaErrorLaunchFailure\n",
                   name, int(err), cudaGetErrorName(err));
      std::exit(99);
    }
    std::exit(0);
  }
  int st = 0;
  if (::waitpid(pid, &st, 0) < 0 || !WIFEXITED(st) || WEXITSTATUS(st) != 0) {
    std::fprintf(stderr, "[moe_meta] trap test %s FAILED (status=0x%x)\n", name, st);
    return 1;
  }
  std::printf("[moe_meta] PASS (trap %s)\n", name);
  std::fflush(stdout);
  return 0;
}

int run_bad_config_death_test() {
  const pid_t pid = ::fork();
  if (pid < 0) return 1;
  if (pid == 0) {
    const minicomm::CommGroup g{0, 3};
    const minicomm::MoEShape bad{256, 8, 7168, 64};  // 256 % 3 != 0
    minicomm::validate_moe_shape(g, bad);
    std::exit(0);
  }
  int st = 0;
  if (::waitpid(pid, &st, 0) < 0 || !WIFSIGNALED(st) || WTERMSIG(st) != SIGABRT) {
    std::fprintf(stderr, "[moe_meta] bad shape death test FAILED (status=0x%x)\n", st);
    return 1;
  }
  std::printf("[moe_meta] PASS (invalid MoEShape SIGABRT)\n");
  std::fflush(stdout);
  return 0;
}

}  // namespace

int main(int argc, char** argv) {
  bool run_abort_tests = true;
  for (int i = 1; i < argc; ++i) {
    if (std::strcmp(argv[i], "--no-abort-tests") == 0) run_abort_tests = false;
  }

  int fails = 0;
  if (run_abort_tests) {
    fails += run_bad_config_death_test();
    fails += run_trap_test("T_overflow", 65, {});
    fails += run_trap_test("expert_oob", 1, {0, 1, 2, 3, 4, 5, 6, 256});
    fails += run_trap_test("duplicate_expert", 1, {5, 10, 5, 20, 30, 40, 50, 60});
  }

  // Main functional + dynamic-T frozen CUDA Graph test (W=8, E=256, K=8, H=7168, M=512).
  const minicomm::CommGroup g{0, 8};
  const minicomm::MoEShape s{256, 8, 7168, 512};
  cudaStream_t stream = nullptr;
  int* d_topk = nullptr;
  int* d_num = nullptr;
  void* d_plan = nullptr;
  const std::size_t plan_bytes = minicomm::moe_route_plan_bytes(g, s);
  CUDA_OK(cudaStreamCreate(&stream));
  CUDA_OK(cudaMalloc(&d_topk, static_cast<std::size_t>(s.max_tokens) * s.top_k * sizeof(int)));
  CUDA_OK(cudaMalloc(&d_num, sizeof(int)));
  CUDA_OK(cudaMalloc(&d_plan, plan_bytes));
  const auto plan = minicomm::make_moe_route_plan(g, s, d_plan, plan_bytes);

  // 1) T=0 (empty rank)
  run_case(g, s, 0, {}, d_topk, d_num, plan, stream, "T=0");

  // 2) T=1, all 8 experts on rank 3 (8-to-1 dedup: send_counts[3] == 1, others == 0)
  run_case(g, s, 1, {96, 97, 98, 99, 100, 101, 102, 127}, d_topk, d_num, plan, stream,
           "T=1_same_rank_dedup");

  // 3) T=512 hot-spot + mixed multi-expert per rank (deterministic hash)
  std::vector<int> h_512(512 * 8);
  for (int t = 0; t < 512; ++t) {
    if (t < 64) {
      // Hot-spot: all 8 distinct experts on rank 0
      for (int k = 0; k < 8; ++k) h_512[t * 8 + k] = (t + k) % 32;
    } else {
      for (int k = 0; k < 8; ++k) h_512[t * 8 + k] = (t * 7 + k * 29) % 256;
    }
  }
  run_case(g, s, 512, h_512, d_topk, d_num, plan, stream, "T=512_mixed");

  // 4) Frozen CUDA Graph replay with dynamic T (0 -> 512 -> 0) via fixed-address `d_num`!
  cudaGraph_t graph = nullptr;
  cudaGraphExec_t graph_exec = nullptr;
  CUDA_OK(cudaStreamBeginCapture(stream, cudaStreamCaptureModeGlobal));
  minicomm::launch_moe_route_plan(g, s, d_topk, d_num, plan, stream);
  CUDA_OK(cudaStreamEndCapture(stream, &graph));
  CUDA_OK(cudaGraphInstantiate(&graph_exec, graph, nullptr, nullptr, 0));

  // Replay T=0 -> T=512 under ONE single res.freeze() using device-side d_num update (zero H2D!).
  minicomm::CommResources res;
  res.init(minicomm::ResourceConfig{0, 1, 0,
                                    "/tmp/minicomm_moe_meta_" +
                                        std::to_string(static_cast<long>(::getpid())) + ".sock",
                                    5000});
  res.freeze();
  const auto wb = minicomm::wrap_stats();
  set_int_kernel<<<1, 1, 0, stream>>>(d_num, 0);
  CUDA_OK(cudaGraphLaunch(graph_exec, stream));
  set_int_kernel<<<1, 1, 0, stream>>>(d_num, 512);
  CUDA_OK(cudaGraphLaunch(graph_exec, stream));
  const auto wa = minicomm::wrap_stats();
  minicomm::reset_runtime_freeze_for_test();
  if (std::memcmp(&wb, &wa, sizeof(wb)) != 0) std::exit(5);
  CUDA_OK(cudaStreamSynchronize(stream));
  {
    std::vector<int> hc(8), hidx(8 * 512), hslot(512 * 8);
    CUDA_OK(cudaMemcpy(hc.data(), plan.send_counts, 8 * sizeof(int), cudaMemcpyDeviceToHost));
    CUDA_OK(
        cudaMemcpy(hidx.data(), plan.send_token_idx, 8 * 512 * sizeof(int), cudaMemcpyDeviceToHost));
    CUDA_OK(
        cudaMemcpy(hslot.data(), plan.token_dst_slot, 512 * 8 * sizeof(int), cudaMemcpyDeviceToHost));
    verify_plan_cpu(g, s, 512, h_512, hc, hidx, hslot, "Graph_T=512");
  }
  // Also verify T=0 Graph output explicitly (after unfreezing for D2H readback).
  set_int_kernel<<<1, 1, 0, stream>>>(d_num, 0);
  CUDA_OK(cudaGraphLaunch(graph_exec, stream));
  CUDA_OK(cudaStreamSynchronize(stream));
  {
    std::vector<int> hc(8);
    CUDA_OK(cudaMemcpy(hc.data(), plan.send_counts, 8 * sizeof(int), cudaMemcpyDeviceToHost));
    for (int r = 0; r < 8; ++r) {
      if (hc[r] != 0) std::exit(6);
    }
  }

  cudaGraphExecDestroy(graph_exec);
  cudaGraphDestroy(graph);
  res.destroy();
  cudaFree(d_plan);
  cudaFree(d_num);
  cudaFree(d_topk);
  cudaStreamDestroy(stream);

  if (fails == 0) {
    std::printf(
        "[moe_meta] PASS (W=8 E=256 K=8 H=7168 M=512: T=0/1/512 dedup CPU oracle + dynamic-T "
        "frozen Graph %s)\n",
        run_abort_tests ? "+ 4 trap/abort negative tests" : "(abort/trap tests skipped)");
  }
  return fails == 0 ? 0 : 1;
}
