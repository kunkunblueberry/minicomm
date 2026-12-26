# RFC: A100 SM80 底层通信原语拆分与演进（PR #4 – PR #11）

> 本 RFC 建立在已合入的 CUDA VMM + UDS `PeerBufferView` 资源层（PR #1–#3）之上，将单机 1~8×A100（SM80 NVSwitch）最底层 P2P 通信原语拆分为 **8 个原子 PR**（每 PR ~200–350 行，一次只实现并验证一个独立能力），为后续 MoE `Dispatch/Combine`（直接反哺 `glminfer`）与 `AllReduce` 打底。

## 1. 设计原则（设备区分 + 大小包分档）

| 维度 | 分档 | 原则 |
| --- | --- | --- |
| **目标设备** | `dst == self`（同卡） | 本地 HBM 向量化直拷（或零拷贝跳过），不走跨卡系统栅栏 |
| **目标设备** | `dst != self`（跨卡 NVLink） | 经 `PeerBufferView.ptrs[dst]` 直写；Push（`put`）为主力，Pull（`get`）作对称原语与对照基准 |
| **包长分档** | 小包（`≤ 4 KiB` ~ `64 KiB`） | 单 CTA 融合 `put + signal` 省核边界；进一步通过内联标记协议（LL / LL128）省整趟 fence + signal RTT |
| **包长分档** | 中大包（`> 64 KiB` ~ 数十 MiB） | 多 CTA 16B（`uint4`）向量化并发搬运 + 同流核边界汇合 + 单写者 `publish`（绝不跨 CTA 自旋防死锁） |

## 2. 底层通信原语总表

| 原语 | 适用场景 | 底层实现方式 | 原子性与内存序保障 |
| --- | --- | --- | --- |
| `signal_sys(remote_sig, val)` | 跨卡通知 / 槽位归还 | PTX `st.release.sys.global.u64`（同线程前序写直接释放；多 CTA 需先汇合） | 此前 NVLink 写严格先于 `val` 可见；每条有向边单写者 |
| `wait_sys(local_sig, target)` | 等待到达 / 等待槽位可用 | 本地紧轮询 PTX `ld.acquire.sys.global.u64` 直到 `>= target` | 看到 `target` 严格先于后续数据读取；128B L2 缓存行对齐 |
| `put_bytes(dst, src, bytes, tid, nthreads)` | 主力 Push 数据搬运 | 16B `uint4` 向量化主循环 + 非对齐首尾安全兜底 | 线程分段无锁协作；`bytes == 0` 零操作返回 |
| `get_bytes(dst, src, bytes, tid, nthreads)` | 对称 Pull 搬运与对比 | 对称 `uint4` 远端读 + 非对齐首尾兜底 | 同上；用于 `lyx` 同台对比 Push vs Pull |
| `put_with_signal(ch, dst_off, src_off, bytes, seq)` | 小包单 CTA 融合发送 | 单 CTA `put_bytes` → `__syncthreads()` → lane 0 `signal_sys` | 块内汇合后再系统级发布，省去核边界开销 |
| `ChannelCtrl`（`ready`/`ack`） | 跨轮安全复用与 Graph 重放 | 64B 隔离 `gpu_seq` / `ready[slot][src]` / `ack[slot][dst]` | 序号常驻 GPU（Graph 安全），写旧槽前必等 `ack(e - depth)` |
| `put_packet` / `wait_packet`（LL / LL128） | 极低延迟小包 | 将 `flag` 内联进定长包；收端逐标记校验还原 | SM80 不假设 128B 原子写，显式处理 32 位回绕 |

## 3. 8 个原子 PR 施工表（PR #4 – PR #11）

| PR | 单一功能 | 预计体量 | 交付内容 | `lyx` 实机验收与防假绿 |
| --- | --- | --- | --- | --- |
| **PR #4** | 系统级内存序信号原语 | ~200 行 | `include/minicomm/p2p.cuh`：`signal_sys`、`wait_sys`、`SignalSlot` | 2 卡 0B 纯信号 10,000 轮平均半 RTT（µs）+ `memcheck 0 errors` |
| **PR #5** | Push 搬运原语（`put_bytes`） | ~250 行 | `p2p.cuh`：`put_bytes`（16B 向量化 + 非对齐首尾） | 1B/13B/4KiB/16MiB + `0xA5` 哨兵 + 2 卡 `put` 带宽（GB/s） |
| **PR #6** | Pull 搬运原语（`get_bytes`） | ~200 行 | `p2p.cuh`：`get_bytes`（对称远端读） | 同形状非对齐 + `0xA5` 哨兵 + 2 卡 `get` vs `put` 延迟/带宽对比 |
| **PR #7** | 小包单 CTA 融合（`put_with_signal`） | ~250 行 | `P2PChannel` POD 视图 + 单 CTA `put_with_signal` | 2 卡 8B/64B/4KiB 半 RTT 对比“分核 `put + signal`” |
| **PR #8** | 跨轮槽位复用（`ChannelCtrl` + `ready`/`ack`） | ~300 行 | 64B 隔离 `gpu_seq`/`ready`/`ack` + 单流 `wait_ack`/`publish`/`wait_ready`/`send_ack` | 故意延迟读者防覆写 + 删 `ack` 变异必红 + 多轮零 CPU 介入 |
| **PR #9** | 多 CTA 大包通道 + CUDA Graph 冻结重放 | ~300 行 | 多 CTA `put_bytes` + 核边界 `publish` 接入 `ChannelCtrl` + Graph 捕获 | 1,000 轮 CUDA Graph 冻结重放（每轮唯一数据 + `--wrap +0` + `memcheck`） |
| **PR #10** | 小包低延迟内联协议（LL / LL128 选优） | ~350 行 | 对比 LL vs LL128，仅将 `lyx` 实测净胜 Simple 的方案合入主干 | `8B–64KiB` 交叉点曲线；破坏第二标记 / 32 位回绕 / 非整包尾部必红 |
| **PR #11** | 尺寸分档路由 + 首个集合原语（等长 `AllToAll`） | ~350 行 | 按实测拐点分流（同卡 / 小包 / 大包）+ 等长 `AllToAll` | 源目标置换 / 漏 self / 尾字节变异必红；同机对标 NCCL |

每个 PR 严格执行：与 `gpt-6.3-astra` 对齐设计 → 实现与自测（`lyx` 实机 + `memcheck`）→ `gpt-6.3-astra` 跨模型独立对抗审查 → 改后全量复测签字 → 合入 `main`。
