# decode 中把 batch 并入 q 轴的轮转（2026-11-29，仿真）

目的：KV 按 token 均分（block 化的简化）保持不变，验证把 batch 维并入 attention 的 q 轴后，decode 中 Q 沿请求轮转（以及 defer）的收益。为了公平，同时给所有方法加入"按请求分块的 context parallel"。

## 实现（原型，未提交）

`AttentionPlan` 新增 `batch`、`defer` 两个字段（`frontend/near_mem/model/attention.py`、`attention_schedule.py`、`attention_flows.py:build_batch`）：

- **batch 轮转（只给 ours）：** 请求 b 的整个 Q 从第 `b % pq` 个 lane 出发，带着 (O, m, l) 依次经过 pq 个 lane，和每个 lane 本地的 KV 计算，KV 不动。pq × pc 可以是 G 的任意分解。`query_tile` 表示每个 lane 每一步处理的请求数。
- **defer（只给 ours）：** Q 在更新之前转发，每一步用新状态，上一步的状态在本步完成后合并进来。对应 GEMM 的 `c_accumulate='defer'`。
- **批量 context parallel（pq=1，所有 ring 方法都有，包括 tp）：** Q 复制到 pc 个段，每个 wave 处理多个请求，KV 跨 wave 预取，相邻请求块重叠。sharded 输出的合并 root 按请求轮换。没有这一项，旧调度一次只处理一个请求、请求之间不预取，tp 基线会被不公平地拉低。
- 检查：小规模问题上 342 个合法方案的数值回放与稠密 attention 完全一致，SRAM 审计不超预算。attention 相关的 157 个测试（含新增的 lowering 和真实模拟器测试）全部通过。

## 整层仿真结果（周期，decode B64，KV 按 token 均分）

| 芯片 / 模型 | 调度 | tp | ours | tp/ours |
|---|---|---|---|---|
| h3_l32 / Llama-8B c512 | 旧调度（`qkv_grouped_20261123`） | 178,493 | 120,056 | 1.487 |
| | 本次 | 168,919（-5.4%） | 104,288（-13.1%） | **1.620** |
| | 参考：按请求放 KV（`attn_probe_20261125`） | 158,992 | 104,663 | 1.519 |
| v256_voxel / Qwen-14B c1K | 旧调度（`attn_probe_20261125`） | 314,119 | 199,896 | 1.571 |
| | 本次 | 282,788（-10.0%） | 138,096（-30.9%） | **2.048** |
| | 参考：按请求放 KV | 240,453 | 128,488 | 1.871 |

本次选中的 attention 方案：

| 芯片 | tp | ours |
|---|---|---|
| h3_l32 | 批量 context parallel：pq=1，pc=8，每个 wave 8 个请求，kv_tile=32 | batch 轮转：pq=8，pc=1，每个 lane 每一步 1 个请求 |
| v256_voxel | 批量 context parallel：pq=1，pc=32，每个 wave 2 个请求 | batch 轮转：pq=32，pc=1，每个 lane 每一步 1 个请求 |

两个芯片上都没有选中 defer。

## attention 相关算子（span，周期）

| 芯片 | 方法 | 调度 | Q 重排 | attention | 两项合计 |
|---|---|---|---|---|---|
| h3_l32 | tp | 旧 | 8,070 | 23,664 | 31,734 |
| | tp | 本次（批量 context parallel） | 8,077 | 19,056 | 27,133 |
| | ours | 旧 | 3,967 | 22,918 | 26,885 |
| | ours | 本次（batch 轮转） | 1,028 | 11,656 | 12,684 |
| v256_voxel | tp | 旧 | 29,619 | 68,833 | 98,452 |
| | tp | 本次（批量 context parallel） | 29,609 | 51,615 | 81,224 |
| | ours | 旧 | 26,370 | 69,313 | 95,683 |
| | ours | 本次（batch 轮转） | 865 | 32,355 | 33,220 |

- **ours 的收益来自两处：** Q 不再复制到 G 个核，只按请求分发一次，Q 重排降到约 1k 周期；attention 本身也快了（v256 上 69.3k 降到 32.4k）。v256 上整层减少的 61.8k 周期中，attention 占 36.9k，Q 重排占 25.5k。
- **tp 的批量 context parallel 只让 attention 本身变快**（v256 上 68.8k 降到 51.6k）。Q 仍要复制到 32 个核，Q 重排不变，约 29.6k。
- **和按请求放 KV 的参考相比：** ours 在 token 均分的布局上已经接近按请求放的整层结果（v256：138k 对 128k；h3_l32：104.3k 对 104.7k），但没有按请求放带来的负载不均。
- **defer 没有带来收益，** 两个芯片上都没被选中，proxy 中也略差。每一步传 Q 的时间本来就和下一步的 KV 预取重叠，defer 只是多了一份状态和一次合并。

## proxy 和仿真（attention 算子）

| 芯片 | tp proxy → 仿真 | ours proxy → 仿真 | attention 的 tp/ours：proxy → 仿真 |
|---|---|---|---|
| h3_l32 | 20.8k → 19.1k | 8.6k → 11.7k | 2.4 → 1.6 |
| v256_voxel | 71.6k → 51.6k | 26.5k → 32.4k | 2.7 → 1.6 |

proxy 让所有核同步推进，会把批量 context parallel 的合并链累加起来，因此明显高估轮转的优势。最终结论以仿真为准。

## 运行时间（含搜索，4 个任务并发，每个 8 个 worker）

| 芯片 | tp | ours |
|---|---|---|
| h3_l32 | 3.7 分钟 | 7.6 分钟 |
| v256_voxel | 24 分钟 | 46 分钟（旧调度 61 分钟） |

v256 上 attention 方案从 12 个增加到 202 个，单算子 proxy 打分约 5 分钟（16 个 worker）。

## 其他

- **prefill 的 Q wave 会重复读 KV（已确认）：** 调度中 Q wave 在外层，每个 wave 都要重新读一遍本地 KV。现有结果里，tp 的 context parallel 方案用了 16–64 个 wave；ours 的 KV 轮转在 512 token 的 prompt 下只要 1 个 wave。改成 KV 在外层主要对 tp 和长 prefill 有帮助，尚未实现。
- **没有考虑请求长度不同的情况：** 本次所有请求长度相同，没有测到 Q 沿请求轮转时，长度差异造成的串行链（bubble）。
