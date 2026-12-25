# minicomm

面向 **NVIDIA A100（SM80，单机 1~8×A100 SXM4-80GB NVSwitch）** 的纯 C++/CUDA 极简高速通信库。

本项目以“亲手写透 GPU 通信库每一层”为核心目标，优先打通 **A100 MoE 高速通信（Dispatch / Combine）**，并逐步补齐通用集合原语，在同机同形状下与 NCCL / MSCCL++ 同台实测对比。

## 设计原则

1. **极简单所有权**：v1 源码收口在 7 个文件内，核心状态由不可复制的 `Comm` 唯一拥有，无 HAL、无 JSON/DSL 解释器、无预埋跨机胶水。
2. **静态冻结与零锁热路径**：启动期一次性完成拓扑检查、显存分配、IPC 映射与预热；冻结后稳态热路径 `0 alloc / 0 free / 0 host sync / 0 lock`，原生支持 CUDA Graph 反复重放。
3. **三层编译/运行期铁笼**：头文件物理遮蔽（`cmake/forbid/`）+ `.o` 符号白名单（`cmake/check_symbols.py`）+ `--wrap` 运行期冻结总闸，边界由工具链强制执行。
4. **实测说话，防假绿**：每个里程碑均配套独立测试裁判（CPU 对照、毒化越界、变异打红、`compute-sanitizer memcheck`）与同机同口径 NCCL / MSCCL++ 对比。

## 里程碑进度

| 阶段 | 内容 | 状态 |
| --- | --- | --- |
| Bootstrap | 仓库规范、架构规划、工作流与 M0 设计 | ✅ 进行中 |
| M0 | UDS 握手、IPC 生命周期、三层铁笼与 56 条有向边往返验证 | 📋 待启动 |
| M1 | `Simple` 单边内存通道、系统级内存序与 `ready`/`ack` 跨轮安全复用 | 📋 规划中 |
| M2 | 低延迟协议（LL / LL128）与小包交叉点实测 | 📋 规划中 |
| M3 | 8 卡等长直接 `AllToAll`（对标 NCCL / MSCCL++） | 📋 规划中 |
| M4 | A100 MoE `Dispatch + Combine`（按目标 rank 去重、动态元数据、加权合并） | 📋 规划中 |
| M5 | CUDA Graph 10 万次重放、Ring `AllReduce` 与 GEMM 计算通信重叠 | 📋 规划中 |

## 文档入口

- [AGENTS.md](AGENTS.md)：项目定位、v1 7 文件骨架、三层铁笼、隔离开发流程与 PR 规范。
- [ROADMAP.md](ROADMAP.md)：参考库对比（MSCCL++ / NCCL / DeepEP / NVSHMEM / Flux）、跨轮复用同步协议、A100 硬件约束与 M0–M5 详细验收标准。
