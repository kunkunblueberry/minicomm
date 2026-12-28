# minicomm 核心架构不变量

本文档固化 `minicomm` 单机多卡通信库的第一性原理数据模型与公开头文件结构体铁笼规则。其中第 3 节列出的 5 条公开头文件静态红线会在每次构建（含增量构建）与 `CTest` 中由 `cmake/check_structs.py` 自动拦截。

## 1. 全库只有 2 种同步机制、3 个设备状态、3 块显存

- **2 种跨卡同步机制**：
  1. `signal_sys` / `wait_sys`：单边系统级 `st.release.sys` + `ld.acquire.sys`（独占 128B 缓存行，大包与控制面专用）。
  2. `LL16 flag`：16B 包内携带双 4B 递增标记（标量 64 位 `relaxed.sys` 读写，小包低延迟专用）。
- **3 个设备状态名**（全部位于 4224B 的 `ChannelCtrl` 中）：
  1. `gpu_seq`：单写者递增轮次号（所有读端完成后由线程 0 推进）。
  2. `ready[2][8]`：写端通知读端「本轮数据已就绪」。
  3. `ack[2][8]`：读端通知写端「本轮数据已读完，槽位可复用」。
- **3 块跨卡显存**：
  1. `ctrl`：控制状态表（`ChannelCtrl`，4224B）。
  2. `data`：大包中转或零拷贝用户显存。
  3. `ll_buf`：小包 LL16 专用中转区（必须与 `data` 物理隔离，初始化期整块清零）。

## 2. 正交 POD 参数模型（禁止套娃打包袋）

所有 CUDA 核函数按需接收以下 **4 个核心正交 POD**（外加局部/定向视图 `P2PChannel`、`MoERoutePlan`、`MoEDispatchRecv`；全部不嵌套、不重复携带 `rank`/`world_size`）：

```text
// 1. 唯一拓扑身份源（8 B）
struct CommGroup { int rank; int world_size; };

// 2. 跨卡控制表地址簿（80 B，depth 构造期锁定为 1 或 2，不可跨轮篡改）
struct PeerCtrl  { ChannelCtrl* ptrs[8]; size_t bytes; int depth; };

// 3. 通用跨卡显存地址簿（72 B，Simple/LL 槽步长由 bytes/(depth*W) 确定性推导）
struct PeerMem   { void* ptrs[8]; size_t bytes; };

// 4. MoE 纯几何形状（16 B，零拓扑字段）
struct MoEShape  { int num_experts; int top_k; int hidden_dim; int max_tokens; };

// 核函数按需组合示例（零多余指针表）：
all_to_all_ll_kernel(CommGroup g, PeerCtrl ctrl, PeerMem ll_mem, ...)   // 不背 data
moe_dispatch_ack_kernel(CommGroup g, PeerCtrl ctrl, timeout_ns)         // 只背 96B
moe_combine_pull_kernel(CommGroup g, MoEShape s, PeerMem partial, ...)  // 不背 ctrl
```

## 3. 自动化结构体铁笼（`cmake/check_structs.py`）

为防止后续开发再次出现「每加一个原语就新建一层 `*Channel` 嵌套打包袋」或「把 `rank`/`world_size` 复制 3~4 遍」的问题，`CMakeLists.txt` 在 `minicomm` 的 `POST_BUILD` 与 `CTest`（`iron_cage_negative_tests`）中强制校验以下 5 条红线：

1. **结构体白名单（`unauthorized-struct`）**：`include/minicomm/` 下只允许白名单内的核心结构体，禁止私自新增 `*Channel`/`*View`/`*Handle` 包装类。
2. **单一拓扑源（`duplicate-topology-field`）**：除 `CommGroup` 及主机侧 `ResourceConfig`/`PeerBufferView` 外，任何结构体禁止声明 `rank` 或 `world_size` 字段。
3. **禁止嵌套打包袋（`nested-pod-bag`）**：除私有 `CommResources::BufferSlot` 外，任何结构体禁止把 `CommGroup`/`PeerCtrl`/`PeerMem`/`MoEShape`/`PeerBufferView` 作为成员字段嵌套。
4. **核函数参数净化（`forbidden-kernel-param`）**：任何 `__global__` 核函数禁止接收 `PeerBufferView` 或 `ResourceConfig`。
5. **头文件行数上限（`header-line-limit`）**：`include/minicomm/` 下任意头文件不得超过 `1500` 行（单 PR 净增建议控制在 `500` 行以内）。
