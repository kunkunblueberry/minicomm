# minicomm 探索方向与参考笔记

> 本文档只记录**方向、硬件尺子与参考线索**，不提前写死文件拆分或协议实现细节；每一步的落地形态以实测数据和实际代码演进为准。

---

## 1. 实机环境与物理尺子

- **主机**：`lyx`（`lyg2122`），**8× NVIDIA A100-SXM4-80GB**，任意两卡之间为 **NV12 全互联 NVSwitch**，CUDA 12.4，内置 `/usr/include/nccl.h`、`compute-sanitizer`、`nsys`。
- **A100 8×NVSwitch 物理上限**（每卡 12 条 NVLink 3.0 × 25 GB/s）：
  - 单卡单向注入上限 `300 GB/s`（双向 `600 GB/s`），整机单向汇聚 `2.4 TB/s`。
  - 理论有效载荷上限：Simple `300 GB/s`（100%）、LL128 `281.25 GB/s`（93.75%）、LL `150 GB/s`（50%）。
- **现实加速靶子（来自 `glminfer` 实测）**：
  - `glminfer` 在 8×A100 `B_dp=1` 解码步总耗时 `37.80 ms`，其中仅 MoE 通信等待（`mode_a_combine_wait 4.77 ms` + `wait_and_plan 2.80 ms`）就占 `7.57 ms/step`（> 20%）。把这一块通信延迟和带宽吃透并压榨到极限，是本项目最直接的工业落点。
- **统一对比口径**：
  - 同机、同形状、同预热、同 Graph 模式、同 SM 预算下，与 NCCL / MSCCL++ / `glminfer` 原路径直接对比；每轮取最慢 rank 耗时报 `p50 / p99`，禁止用双卡峰值乘 7 虚报 8 卡带宽。

---

## 2. 参考库线索（只取 A100 SM80 生效机制）

| 参考库 | 边写边看时重点吸收的机制 | A100 SM80 上不照搬的部分 |
| --- | --- | --- |
| **MSCCL++** | 单边 `MemoryChannel`、纯 POD 设备句柄、IPC 注册与 `LLPacket` 思路 | `Executor`/DSL、`SwitchChannel`（SM90 NVLS）、v1 暂不引入 `PortChannel`/`Proxy` |
| **NCCL** | `LL128`（120B 数据 + 8B 标记 / 128B 行）、Ring/Direct 调度与 `nccl-tests` 带宽口径 | `multimem` / NVLS 多播 |
| **DeepEP** | 机内 MoE Dispatch/Combine（按目标 rank 去重发送，收端再按专家展开） | SM90 TMA / 原生 FP8 / IBGDA 路径 |
| **NVSHMEM** | `put_with_signal` 内存可见性语义，严格区分“源缓冲可复用”与“远端消费完成” | 复杂全局对称堆管理 |
| **ByteDance Flux** | 分块到达触发下游 GEMM 计算，以扣掉通信抢占 SM 后的端到端总耗时为准 | 框架耦合胶水 |

---

## 3. 从零开始的演进主线（边写边测，按需调整）

1. **资源管理与生命周期（起点）**：
   - 先解决 C++ 多卡最底层的 4 样资源：设备与 P2P 拓扑核验、可导出本地显存（数据区 + 信号区）、冷路径本机握手通道（Bootstrap）、远端 IPC 映射与逆序安全释放，并立起最小 CMake 与三层铁笼。
2. **单边内存通道与跨轮复用**：
   - 从最朴素的 P2P 写 + 系统级 `release`/`acquire` 开始，解决跨轮/跨模式无宿主 SHM 屏障的安全复用（`ready`/`ack`），拿到 `lyx` 上真实的延迟与带宽基线。
3. **小包低延迟协议探索（LL / LL128）**：
   - 针对小 batch（如 `B_dp=1`）通信延迟痛点，在 `lyx` 上用一次性实验对比 Simple vs LL vs LL128 的交叉点，只把实测净胜的方案留进主干。
4. **集合原语与 A100 MoE 高速通信**：
   - 打通 8 卡等长 `AllToAll` 与 MoE `Dispatch / Combine`（去重、动态元数据、加权合并），在真实 `glminfer` 形状下同台对比 NCCL / MSCCL++ / 原 `nvlink_ep`。
5. **CUDA Graph 冻结、通用集合扩展与计算通信重叠**：
   - 验证长期 Graph 零分配/零同步重放，按需补齐 `AllReduce` 等通用原语，并探索与 GEMM 重叠后的端到端加速。

---

## 4. A100 SM80 硬件备忘

- **跨进程析构序**：不能单方面 `cudaFree` 本地显存；必须 `排空流/Graph → 全员屏障 → 关远端 IPC 映射 → 全员屏障 → 释放本地显存`。
- **禁止跨 CTA 自旋死锁**：避免已调度的 CTA 占满 SM 去死等尚未被调度的写 CTA。
- **P2P 可达 ≠ 支持远端原子**：显式核验双向 P2P 与 NVLink 路径；SM80 上 `volatile` 向量写不能当 128 位原子用。
- **CUDA Graph 与序号**：跨轮序号必须常驻 GPU 端递增，不能把主机常量捕获进 Graph。
