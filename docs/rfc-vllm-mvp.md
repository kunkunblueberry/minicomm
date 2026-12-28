# RFC: 单机 A100 接入 vLLM / `glminfer` MVP 路线（目标 A）

> **定位**：基于当前 `main`（`7d6fd7c`，已完成单机 1~8×A100 SM80 底层原语、`AllToAll`、MoE `Dispatch/Combine`、`AllReduce/RS/AG` 与结构体铁笼），以**最小增量**把 `minicomm` 接到单机 A100 的 **vLLM / `glminfer`** 推理路径上，实吃延迟与带宽收益。

## 1. 目标与边界

- **明确做（目标 A）**：单机 `1~8×A100-SXM4-80GB`（SM80 全互联 NVSwitch）上的 PyTorch/vLLM 可接入 MVP，支持优雅回退到 NCCL。
- **明确不做（留给以后）**：跨机 RDMA、PCIe/异构拓扑降级路径、Hopper SM90（`multimem`/TMA/原生 FP8）、通用 CI 多架构 wheel 矩阵、大规模重构现有核函数。

## 2. 5 个核心缺口与最小解法

| # | 缺口 | 现状 | MVP 最小解法 |
| --- | --- | --- | --- |
| **1** | **拓扑探测与优雅回退** | 非法参数/不支持拓扑直接 `std::abort()` | 新增只读能力探测 `can_enable_comm(...)`（查 SM80、全互联 P2P、对齐、长度）；公开入口返回显式状态码，由上层无痛回退 NCCL，不再误杀推理进程（核内越界/损坏仍 `__trap()`） |
| **2** | **PyTorch / Python 接入壳** | 仅纯 C++ 头文件 + `fork()` UDS bootstrap | 在独立 `python/` 扩展层提供极薄 `torch.library` / `pybind11` 绑定：直接拿 `c10::cuda::getCurrentCUDAStream()`，用 `torch.distributed`（`all_gather_object` / TCPStore）交换 IPC handle，支持同一进程内 **TP / EP 多通信组并存** |
| **3** | **动态张量生命周期** | 假设调用方提前注册固定 `PeerMem` | 支持两种接入模式：① 固定 IPC workspace + CUDA Graph 捕获期绑定（主力零分配热路径）；② 对接 PyTorch Caching Allocator 的显存指针注册/缓存/显式释放（`cuda_malloc_async`/重分配变更时安全失效或回退 NCCL） |
| **4** | **推理关键算子与精度** | 仅 FP32 / BF16 裸原语；`allreduce.cuh` 距 500 行上限仅余 8 行 | ① `AllReduce`/`RS`/融合核补齐 **FP16**（`__half2` -> FP32 累加 -> `__half2`）；② 优先拆分/精简 `allreduce.cuh` 以遵守 500 行红线；③ 新增 **1 个高价值融合核 `AllReduce + Residual + RMSNorm`**；④ 对齐 vLLM `fused_moe` 输入输出 layout 与 `T=0..M` 动态边界 |
| **5** | **端到端验证与最小打包** | 仅 CTest 与微基准 | ① 最小 `pyproject.toml` / 可编辑安装脚本（`python -m pip install --no-build-isolation -e .`）；② 在 `lyx` 单机 A100 上跑真实模型层/小模型（如 Qwen/Llama TP、DeepSeek-style MoE EP）对比 NCCL 的 **TTFT / TPOT / 数值误差** |

## 3. 架构原则与红线（不破坏现有铁笼）

```text
vLLM / glminfer (Python + PyTorch)
        │  (torch.distributed 交换 IPC handle; 不支持则回退 NCCL)
        ▼
python/ 薄绑定层（仅做张量校验、状态码→异常、取 current CUDA stream）
        │  (零锁、零热路径分配、不污染 include/minicomm/ 核心核)
        ▼
include/minicomm/ 现有 C++/CUDA 正交 POD 核（CommGroup / PeerCtrl / PeerMem / MoEShape）
```

1. **核心头文件保持纯净**：PyTorch / Python / `c10` 依赖严禁漏进 `include/minicomm/`，三层铁笼与 `cmake/check_structs.py`（500 行上限、白名单、禁嵌套）继续 100% 生效。
2. **错误处理分层**：冷路径配置/不支持能力返回明确错误码（供 Python 抛异常或回退 NCCL）；冻结后 GPU 核内非法数据/超时保持 `__trap()`。
3. **保持单所有权**：IPC workspace 与注册缓存仍归属唯一 Owner，析构严格遵守 `排空流/Graph → 全员屏障 → 关远端映射 → 全员屏障 → 释本地显存`。

## 4. 建议 PR 拆分（每 PR 独立验证合入）

| 阶段 | PR 内容 | 关键验收 |
| --- | --- | --- |
| **M1** | 能力探测 `probe_capabilities()` + 入口状态码化（保留严格核内 `__trap()`） | 非法/不支持形状返回非零错误码不崩溃，既有 CTest 全绿 |
| **M2** | `allreduce.cuh` 拆瘦（守 500 行线）+ **FP16** `AllReduce`/`RS` + **Issue #28** Combine 轮转/ILP 实测 | `lyx` FP16 数值对标 CPU FP32 参考、`memcheck` 0 errors、Combine 对比数据 |
| **M3** | `AllReduce + Residual + RMSNorm` 融合核（1-shot/2-step 接入） | 对比“裸 AR + 独立 RMSNorm”同机延迟与精度，冻结 Graph 零分配 |
| **M4** | 独立 `python/` 薄绑定层（`torch.library` + `dist` bootstrap + 多通信组 + workspace/注册缓存） | 单机 2/4/8 卡 PyTorch Eager + CUDA Graph 回归，捕获失败安全回退 NCCL |
| **M5** | `MoE Dispatch/Combine` 对齐 `fused_moe` 布局 + 真实模型层/端到端对比（vLLM / `glminfer`） | 同机同形状 TTFT/TPOT 与精度对比 NCCL（记录真实 `p50/p99`，不虚报） |

## 5. 待对齐决策点

1. **首接目标顺序**：M4/M5 先接 `glminfer`（直接打 `7.57 ms/step` 的 MoE 痛点）还是先接 vLLM `custom_all_reduce`？
2. **动态张量策略**：MVP 期是否接受“非预注册/非 Graph 地址直接回退 NCCL”，避免过早引入复杂的 CUDA IPC handle LRU 缓存？
