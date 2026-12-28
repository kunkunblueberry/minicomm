# RFC: A100 SM80 通用集合原语（AllReduce / ReduceScatter / AllGather）

## 1. 目标与边界
在 `minicomm` 现有正交 POD 底座（`CommGroup`、`PeerCtrl`、`PeerMem`）上补齐通用单机 1~8×A100 集合原语，**零新增结构体**，全面支持 CUDA Graph 冻结零分配重放与 `max_ctas` SM 预算控制，并在同机同注册口径下与 `NCCL-reg` 同台对标。

## 2. 6 条锁死不变式（经 `gpt-6.3-astra` 写码前审阅锁定）

1. **内存布局与对齐**：
   - 复用 `CommGroup(8B)`、`PeerCtrl(80B)`、`PeerMem(72B)` 与 `ChannelCtrl(4224B)`，额外 `arena`/`ctrl` 增量为 `0`。
   - 数据区均要求 16B 对齐；按向量组 `V = 16 / sizeof(T)`（FP32 `V=4`、BF16 `V=8`）向量化读写；2-step 分片按 `ceil(count / V)` 组商余分摊给 `W` 卡，末组不足 `V` 的尾元素由唯一归属线程标量处理。
2. **唯一 Owner 与别名契约**：
   - `CommResources` 唯一持有 VMM/IPC 映射，外部 `register_buffer` 由调用方保活。
   - PR #25 1-shot `AllReduce` 保留普通 `void* dst` 输出，要求 `dst` 与全部 `r ∈ [0, W)` 的 `ctrl` 及 `src` 区间严格互斥（禁止原地与不同 VA 指向同一物理显存的别名）。
   - PR #26 2-step `AllReduce` 统一要求 `PeerMem dst`（IPC 可见输出），零额外 `work` 中转缓冲，Step 1 每 rank 归约写入本卡分片 `dst.ptrs[me][me_slice]`，Step 2 跳过本卡分片并从远端 `dst.ptrs[r][r_slice]` 拉取其余 `W-1` 分片。
3. **静态冻结与 CUDA Graph**：
   - 每 `PeerCtrl` 单流同序重放；冻结后热路径 `--wrap` 增量严格为 `+0 alloc / +0 free / +0 sync`。
4. **8 卡 NVLink 同步序**：
   - 全部原语统一通过 `ctrl_slot_index(e, ctrl.depth)` 索引 `ready[s]`/`ack[s]`，完整兼容 `depth=1/2`。
   - 每步固定「双向 `ready`（`release.sys`/`acquire.sys`）→ 数据读取/归约 → 双向 `ack` → 线程 0 单写 `gpu_seq`」，2-step 消耗 2 个 epoch 无跨步竞态；`count == 0` 仍走完整握手。
5. **实机验证计划**：
   - 覆盖 `depth=1/2`、`W=1/2/3/4/8`、慢卡延迟、非整除尾长、混合空轮次冻结 Graph、别名/越界/非法预算 `SIGABRT` 负测，`lyx` 全量 CTest 与 `compute-sanitizer memcheck --target-processes all`（`0 errors`）。
6. **显式自爆与预算护栏**：
   - 容量乘法溢出、地址回绕、16B/128B 未对齐、区间重叠、`max_ctas < 0 || max_ctas > 65535` 在发射前 `abort()`；`gpu_seq == UINT64_MAX` 或等待超时触发 `__trap()`；`max_ctas == 0` 默认 `32`（配合 4x ILP + 512 线程/CTA 在低 SM 占用下打满 NVLink），支持 `max_ctas < W` 的全局 grid-stride 调度。

## 3. 3-PR 演进拆解
- **PR #25**：`allreduce.cuh` 1-shot Direct Pull `AllReduce`（FP32/BF16）+ `test_allreduce.cu`。
- **PR #26**：独立 `ReduceScatter` / `AllGather` + 零中转 `PeerMem dst` 2-step `AllReduce` 与自动切换入口。
- **PR #27**：`bench_allreduce_vs_nccl.cu` 同台对比 `NCCL-default` / `NCCL-reg`（Eager + Graph）并实测标定 64 KiB 融合阈值与 1-shot/2-step 切换点。
