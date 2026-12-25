# minicomm

> **极简原则**：只留核心目标、单所有权骨架与编译/运行期铁笼，删掉一切过度抽象、跨平台胶水和预埋钩子。

## 1. 定位与边界

- **目标**：面向 **单机 1~8×A100 SXM4-80GB（SM80，全互联 NV12 NVSwitch）** 的纯 C++/CUDA 极简高速通信库。以深度吃透 GPU 通信库全栈机制为目的，优先攻克 **A100 MoE 高速通信（Dispatch / Combine）**，并逐步补齐通用集合原语，在同机同形状下持平或超越 NCCL / MSCCL++。
- **阶段路线**：详见 [ROADMAP.md](ROADMAP.md)（`M0` IPC 生命周期与铁笼 → `M1` Simple 通道与跨轮复用 → `M2` LL/LL128 低延迟协议 → `M3` 等长 AllToAll → `M4` MoE Dispatch/Combine → `M5` CUDA Graph 冻结、Ring AllReduce 与 GEMM 重叠）。
- **v1 明确不做（严禁预埋代码或钩子）**：跨机 RDMA / InfiniBand / `PortChannel` / CPU Proxy 线程（M0–M5 全走完再单开独立实验）、多硬件 HAL（ROCm/CPU 模拟）、JSON/DSL 解释执行器（`Executor`）、Hopper SM90 专属特性（TMA、`multimem`/NVLS、原生 FP8）、Python 绑定。

## 2. 极简骨架（v1 固定 7 个源码文件 + 三层铁笼）

- `include/comm.hpp`：不可复制 `Comm`，唯一拥有本地 arena、控制区和远端 IPC 映射；外借调用方 stream 与输入输出缓冲，返回带明确有效期的视图。
- `src/bootstrap.cpp`：冷路径本机 Unix Domain Socket `allgather`、rank/GPU UUID/版本校验与超时自爆。
- `src/comm.cpp`：双向 P2P/NVLink 拓扑校验、容量检查、静态显存分配、`cudaIpcOpenMemHandle`、运行期冻结与逆序安全释放（调用方先排空销毁 Graph → 关远端映射 → 全员屏障 → 释放本地显存）。
- `src/channel.cuh`：纯 POD 非拥有设备句柄（`Peer[8]` 基址/界限、按源 rank 与槽位隔离的 `ready`/`ack`）。
- `src/protocol.cuh`：Simple 协议（多 CTA 向量化写 + 核边界发布/等待/确认）；LL/LL128 仅在 M2 独立实测有净收益后合入。
- `src/collective.cu`：8 卡等长直接 AllToAll，后续扩展 Ring ReduceScatter + AllGather（AllReduce）。
- `src/moe.cu`：MoE Dispatch（counts → offsets → 按目标 rank 去重 → push → 本地按专家展开）与 Combine（本地加权 → 回推 → 源端求和）。
- **三层铁笼**：
  1. `cmake/forbid/`：预处理遮蔽 `<thread>` `<mutex>` `<shared_mutex>` `<future>` `<condition_variable>`（v1 全仓零锁、零后台线程）。
  2. `cmake/check_symbols.py`：`POST_BUILD` 扫 `.o` 符号白名单——socket/UDS 仅放行 `src/bootstrap.cpp`；GPU 分配/IPC 映射仅放行 `src/comm.cpp`；全仓禁可变全局/静态变量（仅允许明确白名单的运行期冻结门闸）；热路径禁同步拷贝/主机同步。
  3. `--wrap` 运行期冻结总闸：预热与全桶 Graph 捕获完成后冻结，稳态热路径拦截 `cudaMalloc`/`cudaFree`/`cudaStreamSynchronize`/D2H/socket/建线程，违规直接 `abort()`。

## 3. 防膨胀与编码铁律（写代码前必过）

1. **先想清再写**：动任何模块前对齐结构体、唯一 Owner、谁写谁读、同步序和释放序；不确定收益的协议/核优化写独立一次性 spike，留结论扔原型。
2. **先砍再写**：单文件 > 500 行、虚接口 > 3 方法、单次大改 > 1,500 行前必须审视能否删掉 70%；审查优先级：`正确性 > 测试诚实性 > 简洁性 > 类型/布局 > 并发性能 > 边界 > 可观测性`。
3. **默认禁止新建文件**：v1 源码严格收口在上述 7 个文件内，禁止私自拆 `*_helper`/`*_utils`/`*_internal`/`*_adapter`；无第二个真实调用方禁抽抽象层；新旧冲突直接改或删旧路，严禁建 `legacy/` 或平行轨。
4. **根因先于改码**：修任何红灯/挂死/数值偏差必先给出 `Root cause: <X> because <Y>`，查清前禁加判空、retry、静默回退或放宽断言阈值。
5. **二次踩坑必升级**：同类错误第 2 次按 `改架构 > 进铁笼/编译检查 > 补红→绿回归测试 > 写文档` 升级；凡已被编译器或铁笼拦住的规则，立即从文档删除。

## 4. 隔离工作流与实机环境

- **主控与子 Agent 分工**：主对话负责统筹规划、决策与合并；架构审查、写码、**独立写测试**、无状态审 PR 拆成互不共享聊天历史的独立子 Agent，仅凭半页任务简报交接。
- **5 个角色 Skill**（`.agents/skills/`）：`arch-review`（写码前架构对抗）、`independent-test`（独立测试裁判）、`pr-review`（无状态两路并行审 PR）、`cuda-hillclimb`（单假设性能爬山）、`root-cause-harden`（根因与 4 级硬化）。
- **实机验证主机（`lyx` / `lyg2122`）**：8×NVIDIA A100-SXM4-80GB（全互联 NV12 NVSwitch）、CUDA 12.4（`/usr/local/cuda-12.4/bin/nvcc`、`compute-sanitizer`、`nsys`）、`/usr/include/nccl.h`、远程工作目录 `~/kun/minicomm`。上卡前必查空闲 GPU，避免误撞他人任务。

## 5. 分支与 PR 规范（所有提交必须遵守）

- **全量走 PR**：所有代码与文档变更均须切独立分支并通过 `gh pr create` 提 PR 合入 `main`，禁止直推 `main`。
- **PR 正文 5 项缺一不可**：
  1. **做了什么**：改动文件、核心设计与代码体量变化；
  2. **结果如何**：`lyx` 实机编译、铁笼、`compute-sanitizer memcheck`、精度与性能原始数据；
  3. **必要示意图**：涉及内存布局、跨卡同步或状态机时附清晰伪代码或 Mermaid 图；
  4. **为什么这样选**：关键架构取舍、备选对比与清理的旧问题；
  5. **测试诚实性自查（必答）**：明确核查是否存在“照着实现凑绿、跳过热路径、放松阈值或用双卡峰值乘 7 虚报带宽”的情况，如实列出已覆盖与未覆盖盲区。
