# minicomm 架构规划与 M0–M5 路线图

本文档记录 `minicomm` 的学习路径、参考版图、核心同步机制、硬件约束以及 `M0`–`M5` 每个阶段的实测目标与验收标准。

---

## 1. 目标与硬件尺子

- **实机环境**：远程主机 `lyx`（`lyg2122`），**8× NVIDIA A100-SXM4-80GB**，任意两卡之间均为 **NV12 全互联 NVSwitch**，CUDA 12.4，内置 `/usr/include/nccl.h`、`compute-sanitizer`、`nsys`。
- **A100 8×NVSwitch 物理上限**（每卡 12 条 NVLink 3.0，每条单向 25 GB/s）：
  - 单卡单向注入上限：`300 GB/s`（双向 `600 GB/s`），整机单向汇聚 `2.4 TB/s`。
  - 协议有效载荷理论上限（未扣元数据与启动开销）：
    - `Simple`：`300 GB/s`（100%）
    - `LL128`：`281.25 GB/s`（120B 数据 / 128B 行 = 93.75%）
    - `LL` / `LL16` / `LL8`：`150 GB/s`（50% 带宽用于内联标记）
- **统一对标口径**：
  - 下文 `R` 表示**同机、同消息形状、同预热、同 CUDA Graph 模式、同 SM 预算**下，NCCL（grouped send/recv 或对应 collective）与 MSCCL++ 直接核中更快的可用实测基线（缺实现标 `N/A`）。
  - 每轮迭代取 **8 个 rank 中最慢的一张卡** 的耗时，统计 `p50 / p99`，禁止用双卡峰值乘 7 虚报 8 卡带宽。

---

## 2. 参考库版图（只取 A100 SM80 生效机制）

### 2.1 除了 MSCCL++ 的 4 个高价值参考

| 参考库 | A100 SM80 重点吸收的机制 | 明确排除的 Hopper (SM90) / 过重部分 |
| --- | --- | --- |
| **NCCL** (`prims_ll128.h` / `p2p.cc` / `nccl-tests`) | 128B 缓存行内联同步（120B 数据 + 8B 标记）的 LL128 思路；标准 `algbw / busbw` 换算公式 | `multimem` / NVLS 硬件多播 |
| **DeepEP** (`csrc/kernels/intranode.cu`) | 机内 MoE Dispatch/Combine：同一 token 到同一目标 rank 只传一次，收端再按本地专家展开 | 依赖 SM90 TMA / 原生 FP8 / IBGDA 的构建和数字 |
| **NVSHMEM** | 单边 `put_with_signal` 语义：数据先于信号对远端可见，严格区分“本地源缓冲可复用”与“远端消费完成” | 复杂对称堆全局内存管理 |
| **ByteDance Flux** | 分块到达触发下游 GEMM 计算；以“通信占用 SM 后的端到端总耗时”作为唯一胜负判据 | 绑定特定推理框架的融合胶水 |

### 2.2 MSCCL++ 逐模块取舍

| MSCCL++ 模块 | 决策 | 取舍说明 |
| --- | --- | --- |
| `Bootstrap` (`core.hpp`) | 简化重写 | 只保留启动期本机 UDS `allgather` 与退出屏障，去掉通用 TCP 抽象 |
| `RegisteredMemory` / `Communicator` | 保留精髓 | 保留 rank、GPU UUID、缓冲大小、布局版本与两类 IPC 句柄校验交换；去掉 `future`、多 transport、共享指针 |
| `MemoryChannel` / `Semaphore` | 保留精髓 | 保留纯 POD 设备句柄与偏移式单边 `put`；每方向单写者用系统级 `release`/`acquire`，不做远端原子加 |
| `LLPacket` (`packet_device.hpp`) | M2 实验验证 | MSCCL++ 的 `LLPacket` 是 `8B 数据 + 2×4B 标记`（50% 带宽），与 NCCL LL128 不同；实测净胜 Simple 才合入 |
| `PortChannel` / `Fifo` / `Proxy` | v1 删除 | 属于跨机 RDMA/CPU 代理边界，M0–M5 不预埋代码；后续单开跨机实验 |
| `Executor` / `SwitchChannel` | 永久删除 | 去掉 JSON/DSL 解释器（直接分桶选核）；`SwitchChannel` 依赖 SM90 NVLS，A100 不可用 |

---

## 3. 核心机制：脱离宿主屏障的跨轮安全复用

在 `glminfer` 的单机 EP 实现中，紧凑 2D 模式（Mode B）连跑或 A/B 切换共用显存区域，依赖引擎的宿主端 SHM 步屏障防覆写。`minicomm` 作为独立通信库，必须仅靠设备端 `ready`/`ack` 环形槽实现跨轮、跨模式、CUDA Graph 安全的零主机同步复用：

```python
# 同一条调用流上顺序提交，ring_depth = 1..2，跨模式共用单调设备序号
def comm_step(src_buf, dst_buf):
    e = gpu_seq.fetch_add(1) + 1          # 1. 序号常驻 GPU，Graph 多次重放自动递增
    s = (e - 1) % ring_depth              # 2. 槽位按模隔离，不同槽的收发缓冲互不重叠

    if e > ring_depth:                    # 3. 写旧槽前，先确认所有目标卡已读完上一轮数据
        wait_acquire_sys(local_ack[s], e - ring_depth)

    push_all_peers(src_buf, slot=s)       # 4. 多 CTA 向量化写各远端独占区（0 字节也要参与同步）
    launch_publish_kernel(slot=s, seq=e)  # 5. 同流核边界汇合所有写 CTA，再单写者发系统级信号：
                                          #    release_sys(peer[r].ready[s][my_rank], e)

    launch_wait_kernel(slot=s, seq=e)     # 6. 所有发送全部提交后，统一等各源卡到达：
                                          #    acquire_sys(local.ready[s][src_r], e)
    consume_and_finish(dst_buf, slot=s)   # 7. 本地消费/展开（借出视图有效期止于此核完成）
    launch_ack_kernel(slot=s, seq=e)      # 8. 后继核向源卡归还槽位（覆盖全部可能别名的区）：
                                          #    release_sys(peer[src_r].ack[s][my_rank], e)
```

```mermaid
sequenceDiagram
  participant S as Src Rank (Stream)
  participant D as Dst Rank (Stream)
  S->>S: wait_acquire_sys(local_ack[s], e - depth)
  S->>D: push_all_peers -> dst.arena[s][src]
  Note over S: 同流核边界汇合所有写 CTA
  S->>D: publish: release_sys(dst.ready[s][src] = e)
  D->>D: wait: acquire_sys(local.ready[s][src] >= e)
  D->>D: consume / expand (视图有效窗口)
  D->>S: ack: release_sys(src.ack[s][dst] = e)
```

### A100 SM80 硬坑清单（必须写进代码约束）

1. **禁止跨 CTA 自旋死锁**：绝不让正在运行的 CTA 占满 SM 去自旋等待尚未被调度器派发的写 CTA；写完成汇合必须靠同流核边界或严格受限的协作 grid。
2. **P2P 可达不等于支持原子**：建链阶段逐对核验双向 `cudaDeviceCanAccessPeer` 与 NVLink 路径；同步通道坚持每方向单写者 `st.release.sys` / `ld.acquire.sys`。
3. **SM80 无 128 位原子保证**：不能由 `volatile uint4` 写推断 128 位原子可见性；若实验 LL/LL128，必须逐 4B/8B 标记校验并显式处理 32 位序号回绕清理。
4. **Graph 捕获与销毁序**：绝不把主机端常量序号抓进 CUDA Graph；Graph 由调用方持有，销毁 `Comm` 前调用方必须先排空并销毁 Graph，否则关闭远端 IPC 映射会触发非法访存。

---

## 4. M0–M5 渐进式里程碑

| 阶段 | 核心学习主题 | 交付物 | A100 8 卡实测目标（首轮同机标定） | 独立对抗验收与必红变异 |
| --- | --- | --- | --- | --- |
| **M0** | IPC 建链、生命周期、三层铁笼 | `bootstrap.cpp` + `comm.cpp` + `comm.hpp` + `channel.cuh` + `cmake/forbid/` + `check_symbols.py` + `--wrap` 冻结 + `tools/sync-lyx.ps1` + 4 KiB 唯一花纹 56 条有向边往返 | 1/2/4/8 卡通过；100 轮重建 `0` 显存泄漏；冷启动 p99 `< 1s` | 错 UUID / 子进程提前退出限时自爆；5 项铁笼编译负测必挂；`memcheck` 0 errors |
| **M1** | 单边内存通道、系统级内存序、`ready`/`ack` 复用 | `protocol.cuh` Simple 协议（向量化 `put` + `publish`/`wait`/`ack`） | 2 卡 8B 半 RTT `≤ 5 µs`；8 卡每对 16 MiB 并发 push `≥ 180 GB/s/rank` 且 `≥ 0.8 R` | 延迟读者、删 `ack` 导致跨槽覆写、提前发标记三项变异必须打红 |
| **M2** | 低延迟内联标记协议（LL / LL128）与交叉点 | 8B–64 KiB 扫点对比 Simple vs LL（LL128 独立实验，有净胜再合入） | 4 KiB 半 RTT `≤ 3 µs` 且 `≤ 1.1 × R` 延迟 | 破坏第二标记、逼近 32 位回绕、非整包尾部字节三项变异必须打红 |
| **M3** | 集体通信调度与全带宽压榨 | `collective.cu`：8 卡等长直接 `AllToAll`（`remote BW = algbw × 7/8`） | 每 rank 总 128 MiB（含 self）：`≥ 210 GB/s` 且 `≥ 0.9 R` | 源/目标置换错误、漏 self 拷贝、尾字节篡改三项变异必须打红 |
| **M4** | MoE 核心通信（去重、动态元数据、加权 Combine） | `moe.cu`：`BF16 H=7168, K=8, E=256`，每 rank `T=1/8/64/512` 的 `dispatch + combine`（含打包与还原） | `T=512` 均衡有效远端量 `≥ 150 GB/s` 且总耗时 `≤ 1.1 × R`；`T=1` 探索目标 `≤ 30 µs`（按两程唯一远端 token-rank 行计字节，单列元数据） | 0-token 空 rank、全热点单专家、同卡多专家、容量 `+1` 溢出自爆、独立 CPU FP32 加权对照 |
| **M5** | CUDA Graph 冻结、Ring AllReduce 与 GEMM 重叠 | A/B 混排 10 万次 Graph 重放；128 MiB Ring `AllReduce`（`busbw = algbw × 1.75`）；与 GEMM 重叠端到端对比 | 10 万次重放 `--wrap +0/+0/+0`、`Steady_dMB=0.00`、`p99 ≤ 1.1 × R`；AllReduce `≥ 200 GB/s` 且 `≥ 0.9 R` | 随机慢 rank、旧序号污染、删 `ack`、冻结后触发分配自爆 |

---

## 5. M0 动手前设计预览（待确认后由子 Agent 实现）

M0 不写集合核，只把**地基与安全边界**一次性立牢：

1. **进程与启动模型**：Linux 单机、1 进程 1 GPU（测试用 `fork()` 在任何 CUDA 调用前分叉，或由外部 `mpirun` 启动）；通过 `MINICOMM_UDS_PATH`（或显式 `CommConfig::uds_path`）做冷路径本机 Unix Domain Socket `allgather` 与退出屏障，带硬超时（如 10s），任意 rank 提前退出或错配立即报错退出。
2. **握手载荷（固定 POD，无动态序列化）**：
   - `magic` + `layout_version` + `rank` + `world_size` + `device_id`
   - `cudaUUID_t gpu_uuid`（校验无重复绑卡、跨进程指向真实目标卡）
   - `size_t arena_bytes`、`size_t ctrl_bytes`
   - `cudaIpcMemHandle_t arena_handle`、`cudaIpcMemHandle_t ctrl_handle`
3. **逆序安全销毁**：
   - 契约：`~Comm()` / `Comm::destroy()` 前调用方须已排空流并销毁所有引用该 `Comm` 的 CUDA Graph。
   - 顺序：全员 UDS 屏障（确保无 peer 正在读写）→ `cudaIpcCloseMemHandle` 关全部远端映射 → 全员 UDS 屏障（确保所有 peer 已关映射）→ `cudaFree` 释放本地 `arena` 与 `ctrl`。
4. **M0 冒烟验证**：
   - 在 `lyx` 上对 `1 / 2 / 4 / 8` 卡跑 4 KiB 唯一花纹（含 `src_rank`、`dst_rank`、字节偏移哈希）逐对往返检验，确认 8 卡全部 `8 × 7 = 56` 条有向边读写精确无误；
   - 跑 100 轮构造→往返→销毁循环，断言 `cudaMemGetInfo` 净变化 `0` 字节；
   - 运行 5 项铁笼负向编译测试（私自 `#include <thread>`、私自用 `std::mutex`、非 `comm.cpp` 调 `cudaMalloc`、非 `bootstrap.cpp` 调 `socket`、定义可变全局静态变量），必须全部在编译或 `POST_BUILD` 失败。
