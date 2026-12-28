#include "minicomm/allreduce.cuh"
#include "minicomm/bootstrap.hpp"
#include "minicomm/resources.hpp"

#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <nccl.h>
#include <sys/wait.h>
#include <unistd.h>

#include <algorithm>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

namespace {

constexpr std::uint64_t kTimeoutNs = 10000000000ULL;
constexpr std::size_t kPoolBytes = 128u * 1024u * 1024u;  // 128 MiB > 40 MiB A100 L2 (Cold-L2)
constexpr int kTrials = 5;

#define CUDA_OK(expr)                                                               \
  do {                                                                              \
    const cudaError_t _e = (expr);                                                  \
    if (_e != cudaSuccess) {                                                        \
      std::fprintf(stderr, "[bench_ar] CUDA error %s at line %d\n",                 \
                   cudaGetErrorString(_e), __LINE__);                               \
      std::exit(2);                                                                 \
    }                                                                               \
  } while (0)

#define NCCL_OK(expr)                                                               \
  do {                                                                              \
    const ncclResult_t _r = (expr);                                                 \
    if (_r != ncclSuccess) {                                                        \
      std::fprintf(stderr, "[bench_ar] NCCL error %s at line %d\n",                 \
                   ncclGetErrorString(_r), __LINE__);                               \
      std::exit(3);                                                                 \
    }                                                                               \
  } while (0)

__host__ __device__ __forceinline__ float bench_elem_val(int rank, std::size_t idx,
                                                         std::size_t slice_len = 0,
                                                         std::size_t slot_salt = 0) {
  const std::size_t slice_id = (slice_len > 0) ? (idx / slice_len) : 0u;
  const float slot_pulse = ((idx & 63u) == (slot_salt & 63u)) ? 0.0625f : 0.0f;
  return 0.0625f * static_cast<float>(rank + 1) +
         0.03125f * static_cast<float>(idx % 13u) +
         0.0625f * static_cast<float>(slice_id) + slot_pulse;
}

__device__ __forceinline__ std::uint16_t bf16_bits(__nv_bfloat16 b) {
  std::uint16_t u = 0;
  std::memcpy(&u, static_cast<const void*>(&b), sizeof(u));
  return u;
}

__global__ void fill_bf16_kernel(__nv_bfloat16* dst, std::size_t n, int rank,
                                 std::size_t slice_len = 0, std::size_t slot_salt = 0) {
  const std::size_t tid = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  const std::size_t stride = static_cast<std::size_t>(gridDim.x) * blockDim.x;
  for (std::size_t i = tid; i < n; i += stride) {
    dst[i] = __float2bfloat16_rn(bench_elem_val(rank, i, slice_len, slot_salt));
  }
}

// 0-ULP bit-exact BF16 sum verification (exact for all W=1..8, all slices, all 64 slots).
__global__ void verify_bf16_sum_exact_kernel(const __nv_bfloat16* dst, std::size_t n,
                                             std::size_t global_off, int ws, int* errors,
                                             std::size_t slice_len = 0,
                                             std::size_t slot_salt = 0) {
  const std::size_t tid = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  const std::size_t stride = static_cast<std::size_t>(gridDim.x) * blockDim.x;
  const float rank_sum = 0.0625f * static_cast<float>(ws * (ws + 1) / 2);
  int bad = 0;
  for (std::size_t i = tid; i < n; i += stride) {
    const std::size_t gidx = global_off + i;
    const std::size_t slice_id = (slice_len > 0) ? (gidx / slice_len) : 0u;
    const float slot_pulse = ((gidx & 63u) == (slot_salt & 63u)) ? 0.0625f : 0.0f;
    const float exp = rank_sum + static_cast<float>(ws) *
                                     (0.03125f * static_cast<float>(gidx % 13u) +
                                      0.0625f * static_cast<float>(slice_id) + slot_pulse);
    if (bf16_bits(dst[i]) != bf16_bits(__float2bfloat16_rn(exp))) ++bad;
  }
  if (bad > 0) atomicAdd(errors, bad);
}

// 0-ULP bit-exact BF16 AllGather verification.
__global__ void verify_ag_bf16_exact_kernel(const __nv_bfloat16* dst, std::size_t elems_per_rank,
                                            int ws, int* errors, std::size_t slot_salt = 0) {
  const std::size_t tid = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  const std::size_t stride = static_cast<std::size_t>(gridDim.x) * blockDim.x;
  const std::size_t total = elems_per_rank * static_cast<std::size_t>(ws);
  int bad = 0;
  for (std::size_t i = tid; i < total; i += stride) {
    const int r = static_cast<int>(i / elems_per_rank);
    const std::size_t local_i = i % elems_per_rank;
    const __nv_bfloat16 exp = __float2bfloat16_rn(bench_elem_val(r, local_i, 0u, slot_salt));
    if (bf16_bits(dst[i]) != bf16_bits(exp)) ++bad;
  }
  if (bad > 0) atomicAdd(errors, bad);
}

minicomm::PeerMem slice_peer_mem(const minicomm::PeerMem& base, int world_size, std::size_t off,
                                 std::size_t len) {
  minicomm::PeerMem out{};
  out.bytes = len;
  for (int r = 0; r < world_size; ++r) {
    out.ptrs[r] = static_cast<std::uint8_t*>(base.ptrs[r]) + off;
  }
  return out;
}

// Times `fn(slot)` across `iters` (warming up EVERY captured slot first!), then runs post-timing
// 0-ULP verification on BOTH slot 0 and the last slot `num_slots - 1` using the exact timed Graph.
template <typename LaunchFn, typename VerifySlotFn>
double bench_trial_us(minicomm::Bootstrap& boot, cudaStream_t stream, int world_size,
                      bool use_graph, int num_slots, int warmup, int iters, LaunchFn&& launch_fn,
                      VerifySlotFn&& verify_slot_fn) {
  const int eff_warmup = std::max(warmup, num_slots);
  std::vector<cudaGraph_t> grs;
  std::vector<cudaGraphExec_t> ges;
  if (use_graph) {
    grs.resize(num_slots, nullptr);
    ges.resize(num_slots, nullptr);
    for (int s = 0; s < num_slots; ++s) {
      CUDA_OK(cudaStreamBeginCapture(stream, cudaStreamCaptureModeGlobal));
      launch_fn(s);
      CUDA_OK(cudaStreamEndCapture(stream, &grs[s]));
      CUDA_OK(cudaGraphInstantiate(&ges[s], grs[s], nullptr, nullptr, 0));
    }
    for (int i = 0; i < eff_warmup; ++i) CUDA_OK(cudaGraphLaunch(ges[i % num_slots], stream));
  } else {
    for (int i = 0; i < eff_warmup; ++i) launch_fn(i % num_slots);
  }
  CUDA_OK(cudaStreamSynchronize(stream));
  boot.barrier();

  const auto t0 = std::chrono::steady_clock::now();
  if (use_graph) {
    for (int i = 0; i < iters; ++i) CUDA_OK(cudaGraphLaunch(ges[i % num_slots], stream));
  } else {
    for (int i = 0; i < iters; ++i) launch_fn(i % num_slots);
  }
  CUDA_OK(cudaStreamSynchronize(stream));
  const double my_us =
      std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t0).count() /
      iters;

  const int check_slots[2] = {0, num_slots - 1};
  const int n_checks = (num_slots > 1) ? 2 : 1;
  for (int c = 0; c < n_checks; ++c) {
    const int s = check_slots[c];
    verify_slot_fn(s, [&]() {
      if (use_graph) CUDA_OK(cudaGraphLaunch(ges[s], stream));
      else launch_fn(s);
    });
  }

  if (use_graph) {
    for (int s = 0; s < num_slots; ++s) {
      CUDA_OK(cudaGraphExecDestroy(ges[s]));
      CUDA_OK(cudaGraphDestroy(grs[s]));
    }
  }

  double all_us[minicomm::kMaxRanks]{};
  boot.allgather(&my_us, all_us, sizeof(double));
  double worst = 0.0;
  for (int r = 0; r < world_size; ++r) worst = std::max(worst, all_us[r]);
  return worst;
}

double median_of(std::vector<double> v) {
  std::sort(v.begin(), v.end());
  return v[v.size() / 2];
}

bool parse_int_strict(const char* s, int* out) {
  if (s == nullptr || *s == '\0') return false;
  char* end = nullptr;
  const long v = std::strtol(s, &end, 10);
  if (*end != '\0' || v < -1000000 || v > 1000000) return false;
  *out = static_cast<int>(v);
  return true;
}

void run_rank(int rank, int world_size, int gpu_offset, bool use_graph, bool cold_l2,
              const std::string& uds) {
  minicomm::Bootstrap boot;
  boot.init(rank, world_size, uds + "_boot.sock", 15000);

  minicomm::CommResources res;
  res.init(minicomm::ResourceConfig{rank, world_size, rank + gpu_offset, uds + "_res.sock", 15000});
  const minicomm::CommGroup g = res.group();

  ncclUniqueId nid{};
  if (rank == 0) NCCL_OK(ncclGetUniqueId(&nid));
  ncclUniqueId all_ids[minicomm::kMaxRanks]{};
  boot.allgather(&nid, all_ids, sizeof(ncclUniqueId));
  ncclComm_t comm = nullptr;
  NCCL_OK(ncclCommInitRank(&comm, world_size, all_ids[0], rank));

  cudaStream_t stream = nullptr;
  CUDA_OK(cudaStreamCreate(&stream));

  void *reg_src = nullptr, *reg_dst = nullptr, *def_src = nullptr, *def_dst = nullptr;
  void *reg_h_src = nullptr, *reg_h_dst = nullptr;
  NCCL_OK(ncclMemAlloc(&reg_src, kPoolBytes));
  NCCL_OK(ncclMemAlloc(&reg_dst, kPoolBytes));
  NCCL_OK(ncclCommRegister(comm, reg_src, kPoolBytes, &reg_h_src));
  NCCL_OK(ncclCommRegister(comm, reg_dst, kPoolBytes, &reg_h_dst));
  CUDA_OK(cudaMalloc(&def_src, kPoolBytes));
  CUDA_OK(cudaMalloc(&def_dst, kPoolBytes));

  int* d_err = nullptr;
  CUDA_OK(cudaMalloc(&d_err, sizeof(int)));

  const int ctrl_id = res.alloc_buffer(sizeof(minicomm::ChannelCtrl));
  const int src_id = res.register_buffer(reg_src, kPoolBytes);
  const int dst_id = res.register_buffer(reg_dst, kPoolBytes);
  const auto ctrl = minicomm::make_peer_ctrl(g, res.buffer_mem(ctrl_id), 2);
  const auto mc_src_pool = res.buffer_mem(src_id);
  const auto mc_dst_pool = res.buffer_mem(dst_id);

  auto verify_sum_0ulp = [&](const char* tag, void* out_buf, std::size_t n, std::size_t off,
                             std::size_t slice_len, std::size_t slot_salt, auto run_once) {
    CUDA_OK(cudaMemsetAsync(out_buf, 0xA5, n * 2u, stream));
    CUDA_OK(cudaMemsetAsync(d_err, 0, sizeof(int), stream));
    run_once();
    verify_bf16_sum_exact_kernel<<<64, 256, 0, stream>>>(
        static_cast<const __nv_bfloat16*>(out_buf), n, off, world_size, d_err, slice_len,
        slot_salt);
    int h_err = 0;
    CUDA_OK(cudaMemcpyAsync(&h_err, d_err, sizeof(int), cudaMemcpyDeviceToHost, stream));
    CUDA_OK(cudaStreamSynchronize(stream));
    if (h_err != 0) {
      std::fprintf(stderr, "[bench_ar] rank %d %s 0-ULP FAIL (%d errs) n=%zu\n", rank, tag, h_err,
                   n);
      std::exit(4);
    }
    boot.barrier();
  };

  const std::size_t sizes[] = {
      4u << 10, 16u << 10, 64u << 10, 256u << 10,
      1u << 20, 4u << 20,  16u << 20, 64u << 20,
  };

  if (rank == 0) {
    std::printf(
        "\n=== BF16 AllReduce W=%d (%s, %s, %d-trial median, 0-ULP post-verified) ===\n",
        world_size, use_graph ? "CUDA Graph" : "Eager",
        cold_l2 ? "Rotating-128MiB(Cold-L2>=1MiB)" : "Fixed-slot", kTrials);
    std::printf("%-7s | %8s | %8s | %8s | %8s | %8s | %9s | %9s | %7s\n", "Bytes", "NCCL-def",
                "NCCL-reg", "MC-24CTA", "MC-32CTA", "MC-96CTA", "BestNCCL", "MC96-BW", "vsBest");
  }

  const double ar_factor = 2.0 * static_cast<double>(world_size - 1) / static_cast<double>(world_size);
  for (std::size_t bytes : sizes) {
    const std::size_t elems = bytes / 2u;
    // Cap at 64 slots so >=1 MiB spans >=64 MiB (>40 MiB A100 L2) while keeping Graph count small.
    const int num_slots =
        cold_l2 ? static_cast<int>(std::min<std::size_t>(64u, kPoolBytes / bytes)) : 1;
    const int warmup = (bytes >= (16u << 20)) ? 4 : 12;
    const int iters = (bytes >= (16u << 20)) ? 16 : 64;

    for (int s = 0; s < num_slots; ++s) {
      const std::size_t off = static_cast<std::size_t>(s) * bytes;
      fill_bf16_kernel<<<64, 256, 0, stream>>>(
          reinterpret_cast<__nv_bfloat16*>(static_cast<std::uint8_t*>(reg_src) + off), elems, rank,
          0u, static_cast<std::size_t>(s));
      fill_bf16_kernel<<<64, 256, 0, stream>>>(
          reinterpret_cast<__nv_bfloat16*>(static_cast<std::uint8_t*>(def_src) + off), elems, rank,
          0u, static_cast<std::size_t>(s));
    }
    CUDA_OK(cudaStreamSynchronize(stream));
    boot.barrier();

    std::vector<double> samples[5];
    for (int tr = 0; tr < kTrials; ++tr) {
      for (int k = 0; k < 5; ++k) {
        const int v = (k + tr) % 5;
        auto run_ar = [&](int s) {
          const std::size_t off = static_cast<std::size_t>(s) * bytes;
          if (v == 0) {
            NCCL_OK(ncclAllReduce(static_cast<std::uint8_t*>(def_src) + off,
                                  static_cast<std::uint8_t*>(def_dst) + off, elems, ncclBfloat16,
                                  ncclSum, comm, stream));
          } else if (v == 1) {
            NCCL_OK(ncclAllReduce(static_cast<std::uint8_t*>(reg_src) + off,
                                  static_cast<std::uint8_t*>(reg_dst) + off, elems, ncclBfloat16,
                                  ncclSum, comm, stream));
          } else {
            const int ctas = (v == 2) ? 24 : ((v == 3) ? 32 : 96);
            minicomm::launch_allreduce_bf16(g, ctrl, slice_peer_mem(mc_src_pool, world_size, off, bytes),
                                            slice_peer_mem(mc_dst_pool, world_size, off, bytes),
                                            elems, stream, ctas, kTimeoutNs);
          }
        };
        const char* tags[5] = {"NCCL-def", "NCCL-reg", "MC-24CTA", "MC-32CTA", "MC-96CTA"};
        void* vbase = (v == 0) ? def_dst : reg_dst;
        samples[v].push_back(bench_trial_us(
            boot, stream, world_size, use_graph, num_slots, warmup, iters, run_ar,
            [&](int s, auto ro) {
              verify_sum_0ulp(tags[v], static_cast<std::uint8_t*>(vbase) + s * bytes, elems, 0, 0,
                              static_cast<std::size_t>(s), ro);
            }));
      }
    }

    const double u_def = median_of(samples[0]);
    const double u_reg = median_of(samples[1]);
    const double u_24 = median_of(samples[2]);
    const double u_32 = median_of(samples[3]);
    const double u_96 = median_of(samples[4]);
    const double u_best_nccl = std::min(u_def, u_reg);
    const double gb = (static_cast<double>(bytes) / 1e9) * ar_factor;
    if (rank == 0) {
      char sz[32];
      if (bytes >= (1u << 20)) std::snprintf(sz, sizeof(sz), "%zu MiB", bytes >> 20);
      else std::snprintf(sz, sizeof(sz), "%zu KiB", bytes >> 10);
      std::printf("%-7s | %5.1f us | %5.1f us | %5.1f us | %5.1f us | %5.1f us | %5.1f GB/s | "
                  "%5.1f GB/s | %5.2fx\n",
                  sz, u_def, u_reg, u_24, u_32, u_96, gb / (u_best_nccl * 1e-6),
                  gb / (u_96 * 1e-6), u_best_nccl / u_96);
      std::fflush(stdout);
    }
  }

  // Standalone ReduceScatter & AllGather (1/16/64 MiB, Cold-L2>=64MiB, 0-ULP post-verified)
  if (rank == 0) {
    std::printf("\n=== BF16 ReduceScatter & AllGather W=%d (%s, %s, %d-trial median) ===\n",
                world_size, use_graph ? "CUDA Graph" : "Eager",
                cold_l2 ? "Rotating-128MiB(Cold-L2)" : "Fixed-slot", kTrials);
    std::printf("%-9s | %8s | %8s | %8s | %8s | %8s | %9s | %9s | %7s\n", "Op/Total", "NCCL-def",
                "NCCL-reg", "MC-24CTA", "MC-32CTA", "MC-96CTA", "BestNCCL", "MC96-BW", "vsBest");
  }
  const std::size_t rsag_sizes[] = {1u << 20, 16u << 20, 64u << 20};
  const double rsag_factor =
      static_cast<double>(world_size - 1) / static_cast<double>(world_size);

  auto verify_ag_0ulp = [&](const char* tag, void* out_buf, std::size_t recv_elems,
                            std::size_t total_bytes, std::size_t slot_salt, auto run_once) {
    CUDA_OK(cudaMemsetAsync(out_buf, 0xA5, total_bytes, stream));
    CUDA_OK(cudaMemsetAsync(d_err, 0, sizeof(int), stream));
    run_once();
    verify_ag_bf16_exact_kernel<<<64, 256, 0, stream>>>(
        static_cast<const __nv_bfloat16*>(out_buf), recv_elems, world_size, d_err, slot_salt);
    int h_err = 0;
    CUDA_OK(cudaMemcpyAsync(&h_err, d_err, sizeof(int), cudaMemcpyDeviceToHost, stream));
    CUDA_OK(cudaStreamSynchronize(stream));
    if (h_err != 0) {
      std::fprintf(stderr, "[bench_ar] rank %d %s 0-ULP FAIL (%d errs)\n", rank, tag, h_err);
      std::exit(7);
    }
    boot.barrier();
  };

  for (std::size_t bytes : rsag_sizes) {
    const std::size_t recv_elems = (bytes / 2u) / static_cast<std::size_t>(world_size);
    const std::size_t send_bytes = recv_elems * 2u;
    const std::size_t total_bytes = send_bytes * static_cast<std::size_t>(world_size);
    const int num_slots =
        cold_l2 ? static_cast<int>(std::min<std::size_t>(64u, kPoolBytes / bytes)) : 1;
    const int warmup = (bytes >= (16u << 20)) ? 4 : 12;
    const int iters = (bytes >= (16u << 20)) ? 16 : 64;
    const std::size_t rs_off = static_cast<std::size_t>(rank) * recv_elems;

    for (int s = 0; s < num_slots; ++s) {
      const std::size_t off = static_cast<std::size_t>(s) * bytes;
      fill_bf16_kernel<<<64, 256, 0, stream>>>(
          reinterpret_cast<__nv_bfloat16*>(static_cast<std::uint8_t*>(reg_src) + off),
          recv_elems * world_size, rank, recv_elems, static_cast<std::size_t>(s));
      fill_bf16_kernel<<<64, 256, 0, stream>>>(
          reinterpret_cast<__nv_bfloat16*>(static_cast<std::uint8_t*>(def_src) + off),
          recv_elems * world_size, rank, recv_elems, static_cast<std::size_t>(s));
    }
    CUDA_OK(cudaStreamSynchronize(stream));
    boot.barrier();

    std::vector<double> rs_s[5];
    for (int tr = 0; tr < kTrials; ++tr) {
      for (int k = 0; k < 5; ++k) {
        const int v = (k + tr) % 5;
        auto run_rs = [&](int s) {
          const std::size_t off = static_cast<std::size_t>(s) * bytes;
          if (v == 0) {
            NCCL_OK(ncclReduceScatter(static_cast<std::uint8_t*>(def_src) + off,
                                      static_cast<std::uint8_t*>(def_dst) + off, recv_elems,
                                      ncclBfloat16, ncclSum, comm, stream));
          } else if (v == 1) {
            NCCL_OK(ncclReduceScatter(static_cast<std::uint8_t*>(reg_src) + off,
                                      static_cast<std::uint8_t*>(reg_dst) + off, recv_elems,
                                      ncclBfloat16, ncclSum, comm, stream));
          } else {
            const int ctas = (v == 2) ? 24 : ((v == 3) ? 32 : 96);
            minicomm::launch_reduce_scatter_bf16(
                g, ctrl, slice_peer_mem(mc_src_pool, world_size, off, total_bytes),
                static_cast<std::uint8_t*>(reg_dst) + off, recv_elems, stream, ctas, kTimeoutNs);
          }
        };
        const char* tags[5] = {"RS-def", "RS-reg", "RS-24", "RS-32", "RS-96"};
        void* vbase = (v == 0) ? def_dst : reg_dst;
        rs_s[v].push_back(bench_trial_us(
            boot, stream, world_size, use_graph, num_slots, warmup, iters, run_rs,
            [&](int s, auto ro) {
              verify_sum_0ulp(tags[v], static_cast<std::uint8_t*>(vbase) + s * bytes, recv_elems,
                              rs_off, recv_elems, static_cast<std::size_t>(s), ro);
            }));
      }
    }

    for (int s = 0; s < num_slots; ++s) {
      const std::size_t off = static_cast<std::size_t>(s) * bytes;
      fill_bf16_kernel<<<64, 256, 0, stream>>>(
          reinterpret_cast<__nv_bfloat16*>(static_cast<std::uint8_t*>(reg_src) + off), recv_elems,
          rank, 0u, static_cast<std::size_t>(s));
      fill_bf16_kernel<<<64, 256, 0, stream>>>(
          reinterpret_cast<__nv_bfloat16*>(static_cast<std::uint8_t*>(def_src) + off), recv_elems,
          rank, 0u, static_cast<std::size_t>(s));
    }
    CUDA_OK(cudaStreamSynchronize(stream));
    boot.barrier();

    std::vector<double> ag_s[5];
    for (int tr = 0; tr < kTrials; ++tr) {
      for (int k = 0; k < 5; ++k) {
        const int v = (k + tr) % 5;
        auto run_ag = [&](int s) {
          const std::size_t off = static_cast<std::size_t>(s) * bytes;
          if (v == 0) {
            NCCL_OK(ncclAllGather(static_cast<std::uint8_t*>(def_src) + off,
                                  static_cast<std::uint8_t*>(def_dst) + off, recv_elems,
                                  ncclBfloat16, comm, stream));
          } else if (v == 1) {
            NCCL_OK(ncclAllGather(static_cast<std::uint8_t*>(reg_src) + off,
                                  static_cast<std::uint8_t*>(reg_dst) + off, recv_elems,
                                  ncclBfloat16, comm, stream));
          } else {
            const int ctas = (v == 2) ? 24 : ((v == 3) ? 32 : 96);
            minicomm::launch_all_gather(g, ctrl, slice_peer_mem(mc_src_pool, world_size, off, send_bytes),
                                        static_cast<std::uint8_t*>(reg_dst) + off, send_bytes,
                                        stream, ctas, kTimeoutNs);
          }
        };
        const char* tags[5] = {"AG-def", "AG-reg", "AG-24", "AG-32", "AG-96"};
        void* vbase = (v == 0) ? def_dst : reg_dst;
        ag_s[v].push_back(bench_trial_us(
            boot, stream, world_size, use_graph, num_slots, warmup, iters, run_ag,
            [&](int s, auto ro) {
              verify_ag_0ulp(tags[v], static_cast<std::uint8_t*>(vbase) + s * bytes, recv_elems,
                             total_bytes, static_cast<std::size_t>(s), ro);
            }));
      }
    }

    if (rank == 0) {
      const double gb = (static_cast<double>(total_bytes) / 1e9) * rsag_factor;
      const double r0 = median_of(rs_s[0]), r1 = median_of(rs_s[1]);
      const double r24 = median_of(rs_s[2]), r32 = median_of(rs_s[3]), r96 = median_of(rs_s[4]);
      const double rb = std::min(r0, r1);
      const double a0 = median_of(ag_s[0]), a1 = median_of(ag_s[1]);
      const double a24 = median_of(ag_s[2]), a32 = median_of(ag_s[3]), a96 = median_of(ag_s[4]);
      const double ab = std::min(a0, a1);
      std::printf(
          "RS %2zu MiB | %5.1f us | %5.1f us | %5.1f us | %5.1f us | %5.1f us | %5.1f GB/s | "
          "%5.1f GB/s | %5.2fx\n",
          bytes >> 20, r0, r1, r24, r32, r96, gb / (rb * 1e-6), gb / (r96 * 1e-6), rb / r96);
      std::printf(
          "AG %2zu MiB | %5.1f us | %5.1f us | %5.1f us | %5.1f us | %5.1f us | %5.1f GB/s | "
          "%5.1f GB/s | %5.2fx\n",
          bytes >> 20, a0, a1, a24, a32, a96, gb / (ab * 1e-6), gb / (a96 * 1e-6), ab / a96);
      std::fflush(stdout);
    }
  }
  boot.barrier(); res.destroy();
  CUDA_OK(cudaFree(d_err)); CUDA_OK(cudaFree(def_dst)); CUDA_OK(cudaFree(def_src));
  NCCL_OK(ncclCommDeregister(comm, reg_h_dst)); NCCL_OK(ncclCommDeregister(comm, reg_h_src));
  NCCL_OK(ncclMemFree(reg_dst)); NCCL_OK(ncclMemFree(reg_src)); NCCL_OK(ncclCommDestroy(comm));
  CUDA_OK(cudaStreamDestroy(stream)); boot.close(); std::exit(0);
}

}  // namespace

int main(int argc, char** argv) {
  int world_size = 2, gpu_offset = 0;
  bool use_graph = true, cold_l2 = true;
  for (int i = 1; i < argc; ++i) {
    if (std::strcmp(argv[i], "--world") == 0 && i + 1 < argc) {
      if (!parse_int_strict(argv[++i], &world_size)) return 1;
    } else if (std::strcmp(argv[i], "--gpu-offset") == 0 && i + 1 < argc) {
      if (!parse_int_strict(argv[++i], &gpu_offset)) return 1;
    } else if (std::strcmp(argv[i], "--graph") == 0) use_graph = true;
    else if (std::strcmp(argv[i], "--eager") == 0) use_graph = false;
    else if (std::strcmp(argv[i], "--cold-l2") == 0) cold_l2 = true;
    else if (std::strcmp(argv[i], "--warm-l2") == 0) cold_l2 = false;
    else {
      std::fprintf(stderr, "Usage: %s [--world W] [--gpu-offset K] [--graph|--eager] [--cold-l2|--warm-l2]\n",
                   argv[0]);
      return 1;
    }
  }
  if (world_size < 1 || world_size > minicomm::kMaxRanks || gpu_offset < 0 ||
      gpu_offset > minicomm::kMaxRanks - world_size) return 1;

  const std::string uds = "/tmp/minicomm_bench_ar_" +
                          std::to_string(static_cast<long>(::getpid())) + "_w" +
                          std::to_string(world_size);
  pid_t pids[minicomm::kMaxRanks]{};
  for (int r = 0; r < world_size; ++r) {
    const pid_t pid = ::fork();
    if (pid < 0) return 1;
    if (pid == 0) run_rank(r, world_size, gpu_offset, use_graph, cold_l2, uds);
    pids[r] = pid;
  }
  int fails = 0;
  for (int r = 0; r < world_size; ++r) {
    int st = 0;
    if (::waitpid(pids[r], &st, 0) < 0 || !WIFEXITED(st) || WEXITSTATUS(st) != 0) {
      std::fprintf(stderr, "[bench_ar] rank %d failed (status=0x%x)\n", r, st);
      ++fails;
    }
  }
  return fails == 0 ? 0 : 1;
}
