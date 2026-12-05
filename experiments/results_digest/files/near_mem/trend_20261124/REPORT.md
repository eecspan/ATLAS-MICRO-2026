# 趋势实验（2026-11-24，proxy）

所有数值都是 proxy 打分（`best_whole`，单位为周期），没有仿真。按以往校准，仿真加速比约为 proxy 的 0.9 倍。代码基于 7b9637a（QKV 分组布局），另加未提交的 proxy 频率换算（只影响 v256_voxel）。方法：tp、ours、dram；表中为 tp/ours 和 dram/ours，大于 1 表示 ours 更快。

## 芯片

| 名称 | 核数 | MAC/核 | SRAM/核 | DRAM/核 | 链路 | 频率 |
|---|---|---|---|---|---|---|
| h3_l32 | 64 | 3840 | 1 MiB | 4×64 GB/s | 32 B | 1 GHz |
| h3（h3_compute2x） | 64 | 3840 | 1 MiB | 4×64 GB/s | 64 B | 1 GHz |
| v64 | 64 | 4096 | 8 MiB | 4×64 GB/s | 64 B | 1 GHz |
| v256 | 256 | 1024 | 2 MiB | 1×64 GB/s | 32 B | 1 GHz |
| v256_mac512 | 256 | 512 | 2 MiB | 1×64 GB/s | 32 B | 1 GHz |
| v256_sram1m | 256 | 1024 | 1 MiB | 1×64 GB/s | 32 B | 1 GHz |
| v256_voxel | 256 | 1024 | 2 MiB（1024 B/cycle） | 1×64 GB/s = 40 B/cycle | 32 B | 1.6 GHz |

v64 与 v256 的总算力、总 SRAM、总 DRAM 带宽相同。v256_voxel 按 Voxel Table 2/3 设置频率和 SRAM 带宽；DRAM 只能按整数个 64 GB/s 通道配置，为 40 B/cycle（Voxel 29.3）。

## 1. 上下文长度（h3_l32）

| 模型 | 场景 | 512 | 2K | 8K | 32K |
|---|---|---|---|---|---|
| Llama-8B | decode B64 | 1.60 | 1.47 | 1.27 | 1.10 |
| Qwen-32B | decode B64 | 1.52 | 1.45 | 1.30 | 1.13 |

| 模型 | 场景 | prompt 2K | 8K | 32K |
|---|---|---|---|---|
| Llama-8B | prefill（512 chunk） | 1.83 | 1.64 | 1.36 |
| Qwen-32B | prefill（512 chunk） | 1.67 | 1.58 | 1.39 |

上下文越短，优势越大。上下文变长后 attention 占比上升，而在下面两种情况下 ours 的最优 attention 方案就是 TP 用的 context parallel，GEMM 上的优势因此被稀释。32K 时 decode 仍有 1.10–1.13。

- decode：每个请求只有 1 个 query，KV 在不同核之间没有复用，不移动 KV、只移动 Q 和部分结果（context parallel）就是最优，轮转无从发挥。仿真中 attention 算子本身两种方法几乎相同（Llama-8B decode c512：tp 23.7k，ours 23.0k 周期），decode 的收益来自 GEMM 和重排算子。
- prefill：短到中等 prompt 下 ours 选择 KV 轮转（query_parts=8），仿真中 attention 加 query 重排从 120.9k 降到 50.3k 周期（Llama-8B prefill 2K，2.4 倍）；32K prompt 时 KV 远大于 Q，ours 改选与 TP 相同的 context parallel（h3_l32 上两个模型都是如此）。

## 2. 模型大小

- 短上下文时小模型增益更大：decode 512 上 Llama-8B 1.60、Qwen-32B 1.52；prefill 2K 上 1.83 和 1.67。256 核上 Qwen-14B 1.65、Qwen-32B 1.57。
- 长上下文时两者接近，32B 略高（32K decode 1.13 对 1.10）：32B 的 GEMM 相对 attention 更重。
- v64 上 14B 和 32B 都是 1.38。

## 3. 链路宽度（h3_l32 的 32 B 对 h3 的 64 B）

| 场景 | 32 B | 64 B |
|---|---|---|
| Llama-8B decode 512 | 1.60 | 1.49 |
| Llama-8B decode 8K | 1.27 | 1.21 |
| Llama-8B prefill 2K | 1.83 | 1.49 |
| Llama-8B prefill 32K | 1.36 | 1.24 |
| Qwen-32B decode 512 | 1.52 | 1.36 |
| Qwen-32B prefill 2K | 1.67 | 1.38 |

链路越窄，增益越大，prefill 上最明显。

## 4. 核数（总资源相同）

| 场景 | v64 tp/ours | v256 tp/ours | v64 ours 周期 | v256 ours 周期 |
|---|---|---|---|---|
| Qwen-14B decode B64 c1K | 1.38 | 1.65 | 125,767 | 149,408 |
| Qwen-32B decode B64 c1K | 1.38 | 1.57 | — | — |
| Qwen-14B prefill 2K | 1.46 | 1.67 | — | — |

核数越多，增益越大，但 256 核的绝对周期数更多：总资源相同时，核数多只会增加通信，而且 v256 链路只有 32 B。

## 5. 算力、SRAM 和 Voxel 配置（256 核，Qwen-14B decode B64 c1K）

| 芯片 | tp/ours | dram/ours |
|---|---|---|
| v256 | 1.65 | 3.78 |
| v256_mac512（算力减半） | 1.40 | 2.78 |
| v256_sram1m（SRAM 减半） | 1.65 | 3.79 |
| v256_voxel（1.6 GHz，SRAM 1024 B/cycle） | 1.83 | — |

- 算力减半后增益下降：计算占比上升，NoC 和 DRAM 的差异被稀释。
- SRAM 从 2 MiB 减到 1 MiB 没有影响。
- Voxel 配置下增益最大：每周期 DRAM 带宽更低，访存更受限。

## 6. DRAM baseline

- prefill：64 核上 dram/ours 为 1.07–1.28，上下文越长越接近；256 核上明显拉大（Qwen-14B prefill 2K：v64 1.19，v256 1.46）。
- decode：dram/ours 为 2.0–31，随上下文快速增长（h3_l32 Llama-8B：512 为 4.0，2K 为 9.6，8K 为 19.4，32K 为 31）。原因是 dram baseline 的 attention 规定必须让 KV 在 DRAM 中轮转，不退回 TP 或 local，KV 越长搬运越多。它在 decode 上的数字主要反映这条规则，而不是 GEMM 数据流的差距。

## 7. 搜索时间（单个 screen，12 个 worker，与其他 screen 并发）

| 芯片 | 场景 | tp | ours | dram |
|---|---|---|---|---|
| 64 核 | decode 8B | 0.8–2.5 分钟 | 4–5 分钟 | 3–7 分钟 |
| 64 核 | decode 32B | 1–4 分钟 | 6–9 分钟 | 4–8 分钟 |
| 64 核 | prefill 8B | 1.3–4.4 分钟 | 7–15 分钟 | 8–14 分钟 |
| 64 核 | prefill 32B | 2–5 分钟 | 14–22 分钟 | 12–18 分钟 |
| 256 核 | decode 14B/32B | 7.5–8 分钟 | 33–41 分钟 | 23–28 分钟 |
| 256 核 | prefill 14B | 10 分钟 | 67 分钟 | 104 分钟 |

- 256 核约为 64 核的 6–8 倍。
- 上下文变长对 tp 和 dram 影响较大（Llama-8B decode 512 到 32K：tp 52 到 148 秒，dram 197 到 428 秒），对 ours 影响较小（244 到 301 秒）。
- 这些时间是在 2–3 个 screen 并发、机器上还有其他用户的情况下测的，单独运行会快一些。

## 8. DRAM 模型标定（每核 1 通道）

用 `frontend.near_mem.experiments.dram_calibration` 在 4 核、每核 1 个通道的芯片上各跑 163 个用例（结果在 `calibration/`）：

| 芯片 | ROW（1 GHz 周期） | OVERLAP | 中位误差 | p90 误差 |
|---|---|---|---|---|
| 1 通道，1 GHz | 39.1 | 20.0 | 5.0% | 14.1% |
| 1 通道，1.6 GHz | 39.1 | 19.7 | 5.0% | 14.2% |
| proxy 现用值（2–32 通道拟合） | 37.1 | 17.2 | | |

两个频率换算后一致，说明常数按频率换算是正确的；1 通道与现用值只差约 5%，不需要重新拟合。

## 对主实验配置的建议

1. 上下文用短到中等：decode 512–2K，prefill prompt 2K–8K。32K 只作为敏感性分析的点。
2. 芯片优先选通信受限的：32 B 链路的 64 核芯片，或 256 核 Voxel-like 芯片（增益最大，也便于和已有工作对比）。
3. 模型可以覆盖 8B 到 32B；短上下文下小模型增益更大，但差距不大。
4. 256 核的搜索时间约为 64 核的 6–8 倍（ours 每个点 decode 约 35 分钟、prefill 约 70 分钟），只适合少量点。256 核的仿真时间还没测，正式使用前需要先测一次，并用仿真核对 256 核的 proxy。
5. dram baseline 的 decode 数字受 KV 轮转规则主导，需要决定是在论文中说明，还是允许它的 attention 不轮转。
