# 硬件/负载搜索：哪里能相对所有 baseline 跑到 1.5x

代码：`experiments/hw_search/`（未入库）：`hardware.py` 生成芯片，`screen.py` 只跑搜索不模拟（整图 ScheduleProxy 分数），`queue.py` 批量筛，`simulate.sh` 完整模拟（keep=8，与主实验同一协议），`summary.py`/`report.py` 汇总。
TP 已用公平 tile 规则（commit d0fd0ff）。所有芯片 64 核 8x8 mesh、1 GHz，HB-DRAM 每通道 64 GB/s。

## 1. 硬件配置（都按论文总量拆到 64 核）

| 名称 | 依据 | MAC/核 | DRAM/核 | SRAM/核 | 链路 | 芯片总量 | FLOP:B | √P·F·b/B_link |
|---|---|---:|---:|---:|---:|---|---:|---:|
| h1 | ATLAS 总量，每链路 128 B（当前"1.1x"那颗） | 1920 | 256 B/c | 1 MiB | 128 B | 246 TFLOPS / 16.4 TB/s | 15 | 240 |
| h2 | 同上，保持 ATLAS 4x4 的二分带宽 512 B/c | 1920 | 256 | 1 MiB | 64 | 同上 | 15 | 480 |
| h3 | 算力 2x（DeepStack 367、Voxel 839 TFLOPS 之间），二分带宽 = ATLAS | 3840 | 256 | 1 MiB | 64 | 492 TFLOPS / 16.4 TB/s | 30 | 960 |
| h3_l32 | h3，链路 32 B（DeepStack 外层 60–112 GB/s，Voxel 每链路 32 B） | 3840 | 256 | 1 MiB | 32 | 同上 | 30 | 1920 |
| h4 | Voxel 总量（256 核×1024 MAC、12 TB/s、2 MB SRAM）并为 64 核，二分带宽 = Voxel | 4096 | 128 | 4 MiB | 64 | 524 TFLOPS / 8.2 TB/s | 64 | 1024 |
| h4_l32 | h4，链路 32 B（Voxel 原始链路宽度） | 4096 | 128 | 4 MiB | 32 | 同上 | 64 | 2048 |
| h5 | DeepStack（367 TFLOPS、13.1 TB/s） | 2880 | 192 | 1 MiB | 64 | 369 TFLOPS / 12.3 TB/s | 30 | 720 |

## 2. 规律（proxy 筛选 ~190 个点）

- 对 TP 的收益由 Γ = √P·F·b/(H·B_link) 决定（每核算力 / 链路带宽 / 模型宽度）：TP 的 activation all-gather、split-K reduce-scatter 与 relayout 是串行的，开销 ∝ Γ；ours 把它们换成与计算重叠的传递。h1→h2→h3→h3_l32 单调上升（Llama-8B decode proxy 1.15→1.25→1.52→1.65）。
- decode 中 attention（读 KV）两边相同，会稀释收益：context 越短、KV head 越少越好。Qwen2.5-7B（4 KV head）明显好于 Llama-3-8B（8 KV head）。
- decode batch 要 ≥ 平衡点 B* = F·b/B_dram（h3: 30, h4: 64）；低于它 GEMM 受 DRAM 限制，两边都只读一次权重。
- 模型越宽（Qwen-14B/32B，H=5120）收益越小；3B/7B/8B 最好。
- T10 与 Flash 在弱 NoC 下都远落后（远端读 / 权重 all-gather 走 NoC），瓶颈始终是 TP。
- 能耗收益很小（ours/TP 0.84–0.97）；计算利用率约为 TP 的 1.5x。

## 3. 模拟器验证结果（keep=8，与主实验同协议）

| chip | point | ours cycles | tp/ours | t10/ours | flash/ours | dram/ours | ours/tp compute util | ours/tp energy |
|---|---|---|---|---|---|---|---|---|
| h3_compute2x | llama3b_q512_b1_c1280 | 311,172 | 1.58 | 2.17 | - | - | 0.72/0.45 | 0.90 |
| h3_compute2x | llama8b_q1_b64_c1024 | 119,465 | 1.37 | - | - | - | 0.49/0.36 | 0.97 |
| h3_compute2x | llama8b_q1_b64_c512 | 107,399 | 1.41 | - | - | - | 0.54/0.38 | 0.97 |
| h3_compute2x | llama8b_q512_b1_c1280 | 568,272 | 1.49 | - | - | - | 0.83/0.56 | 0.92 |
| h3_compute2x | qwen7b_q1_b64_c512 | 113,116 | 1.46 | - | - | - | 0.54/0.37 | 0.93 |
| h3_l32 | llama3b_q1_b64_c512 | 82,056 | 1.49 | - | - | - | 0.33/0.22 | 0.89 |
| h3_l32 | llama8b_q1_b64_c512 | 126,652 | 1.49 | 8.78 | 13.11 | - | 0.46/0.31 | 0.90 |
| h3_l32 | llama8b_q512_b1_c1280 | 706,626 | 1.70 | 3.22 | - | - | 0.67/0.39 | 0.86 |
| h3_l32 | qwen7b_q1_b64_c1024 | 131,624 | 1.66 | 9.91 | 3.29 | - | 0.48/0.29 | 0.89 |
| h3_l32 | qwen7b_q1_b64_c512 | 124,921 | 1.69 | - | - | - | 0.49/0.29 | 0.89 |
| h4_l32 | llama8b_q1_b128_c512 | 270,215 | 1.58 | 5.24 | 1.80 | - | 0.40/0.25 | 0.84 |

Flash prefill（h3_l32 Llama-8B）每个模拟进程约 140 GB，曾逼近机器内存，改为 keep=1 单独模拟 proxy 最优图，但该进程 96 分钟后仍在以约 5 GB/min 增长（已达 383 GB），为保护机器终止；该点 Flash 只报 proxy 比值 21x（Flash 的 sim/proxy 稳定在 1.06–1.08）。
h3 Llama-3B prefill 的 Flash 只有 proxy（1.70x，Flash 的 sim/proxy 为 1.06–1.08）。DRAM baseline 只有 proxy：h3_l32 Llama-8B prefill 1.26x（proxy 低估 DRAM 约 7–14%），decode 两点 4.2–4.4x。

proxy 校准（sim/proxy）：ours 1.03–1.18（链路越弱越乐观），TP 0.93–1.13，Flash 1.06–1.08，T10 1.25–1.37。proxy 的"对 TP 加速比"约需乘 0.9。

## 4. 推荐展示的点

| 场景 | 芯片 | 负载 | vs TP | vs T10 | vs Flash |
|---|---|---|---:|---:|---:|
| prefill | h3（二分带宽 = ATLAS） | Llama-3.2-3B，chunk 512，context 1280 | 1.58 | 2.17 | 1.70 (proxy) |
| prefill | h3_l32 | Llama-3-8B，chunk 512，context 1280 | 1.70 | 3.22 | 21 (proxy) |
| decode | h3_l32 | Qwen2.5-7B，B64，context 1024 | 1.66 | 9.91 | 3.29 |
| decode | h3_l32 | Qwen2.5-7B，B64，context 512 | 1.69 | – | – |
| decode | h4_l32（Voxel） | Llama-3-8B，B128，context 512 | 1.58 | 5.24 | 1.80 |
| decode | h3_l32 | Llama-3-8B，B64，context 512 | 1.49 | 8.78 | 13.1 |

在 ATLAS 等二分带宽的 h3 上，decode 对 TP 为 1.37–1.46（达不到 1.5），prefill 为 1.49–1.58。

## 5. 期间的改动与注意

- `frontend/near_mem/experiments/transformer.py`：`_schedule_score` 对编译失败的 GEMM 候选一律返回 None（此前只有 ours/dram 这样做，T10 遇到 Qwen2.5-7B 的 qkv 融合 RoPE 非法 tile 会整次运行崩溃）。未提交。
- 内存：Flash prefill 一个模拟进程约 140 GB；后台 `memguard.sh` 在可用内存 < 150 GB 时杀最大的模拟进程（日志 `memguard.log`）。
- 已删除所有模拟的 `core_*.yaml`；保留 summary/result/graph/search/measurements。
