# RFC: A100 SM80 单机 MoE 通信架构（去重 Dispatch + 加权 Combine）

## 1. 目标与边界

- **硬件与形态**：单机 `1~8×A100-SXM4-80GB`（全互联 NV12 NVSwitch），典型负载 BF16 `H=7168, K=8, E=256, T=1/8/64/512`。
- **核心机制**：借鉴 DeepEP 同机思路——同一 token 命中同一目标 rank 的多个不同专家时，**跨 NVLink 只传 1 份 BF16 行**，接收端按本地专家计算后，先在本地做 FP32 加权归约再**只回传 1 份**。
- **明确不做**：无运行期动态分配、无主机同步、无跨 CTA 自旋死锁、无 SM90 TMA/NVLS 依赖。

## 2. 6 条锁死不变式

1. **固定槽内存布局（零前缀和、16B 对齐）**：
   - 令 `M = max_tokens_per_rank`、`W = world_size`、`E_local = E / W`（要求 `E % W == 0`、`H % 8 == 0`、`1 <= K <= 16`）。
   - 每行 BF16 为 `2 * H` 字节（16B 对齐）。
   - 发送侧固定槽：`send_counts[W]`、`send_token_idx[dst * M + i]`、`token_dst_slot[t * W + dst]`（无命中为 `-1`）。
   - 接收侧固定槽：`recv_counts[W]`、`recv_tokens[(src * M + i) * H]`（`2 * W * M * H` B）、`recv_topk_idx[(src * M + i) * K]`（`int32`）、`recv_topk_weights[(src * M + i) * K]`（`float`）。
   - Combine 中间输出（已注册 `PeerBufferView`）：`partial_out[(src * M + i) * H]`（`2 * W * M * H` B）。
2. **单所有权与极细 PR 拆分**：
   - `CommResources` 唯一拥有所有 IPC `PeerBufferView`（独立 4,224B `ChannelCtrl`、`src_v`、`meta_v`、`partial_v`）；调用者持有本地 `MoERoutePlan` 直至 Combine 完成。
   - 拆分为 3 个独立 PR（每个 < 500 行、每次 1–2 个点）：
     - **PR #16**：本 RFC + 本地去重路由元数据核 `moe_build_route_plan`。
     - **PR #17**：零拷贝直拉 `Dispatch`（复用 4,224B `ChannelCtrl`，`ack` 前完成 `topk_idx`/`topk_weights` 复制）。
     - **PR #18**：本地 FP32 加权归约 + 反向直拉 `Combine`（先按 `K` 序再按 `rank` 序累加，模拟中间 BF16 舍入并与全 FP32 误差对标）。
3. **静态冻结与 CUDA Graph**：
   - 动态 token 数 `const int* d_num_tokens` 位于固定设备地址，支持同一冻结 Graph 在 `T=0`（空 rank）与 `T=M`（满载）间无缝重放；设备端 `uint64_t gpu_seq` 推进，`--wrap +0/+0/+0`。
4. **8 卡 NVLink 同步序**：
   - 每阶段全员（含 `T == 0` 空 rank）走独立 4,224B `ChannelCtrl`（交替双槽 `s = (e - 1) & 1`）：`ready release/acquire` -> 多 CTA 独立 `pull` 核 -> `ack release/acquire` + 单写者推进 `gpu_seq = e`。
5. **实机验收**：
   - `lyx` 跑全量 `CTest`、`compute-sanitizer memcheck`、`SIGABRT`/`__trap()` 负测、动态空/满 Graph 与非对称 `f_e(x)` CPU 独立对照。
6. **显式自爆**：
   - 非法 `MoEConfig` 主机 `abort()`；核内 `T < 0 || T > M`、`expert_id < 0 || expert_id >= E` 或同一 token 内出现重复 `expert_id` 直接 `__trap()`；同一 rank 内不同专家合法保留并去重为 1 次传输。
