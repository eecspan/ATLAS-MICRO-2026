# 实验结论摘要

`results/` 不进 git。本目录的 `files/` 镜像了每个运行的 `summary.json`、各实验的报告（md/tsv/csv/txt）和小的分析 JSON，路径与 `results/` 下一致；`index.csv` 每行对应一个 `summary.json`，`EXPERIMENTS.md` 每行对应一个实验目录。没有带过来的是逐候选的大文件（`manifest.json`、`result.json`、`results.json`、`graph.json`、`search.json`、`nomination.json`、`measurements.json`、`screen.json`）、每核程序和论文文本，需要时到原机器的 `results/` 下取。重新生成：`python -m experiments.results_digest.collect`。

已有报告的实验，结论见其 `REPORT.md`：`attn_batch_20261129`、`attn_probe_20261125`、`e2e_qwen32b_mesh64_safe_cleanup_20261117`、`hw_search_20261118`、`trend_20261124`。下面补充最近三个没有写报告的实验。

## attn_rot_20261129：segment 旋转是否被选中

6 个 prefill attention 场景（h3_l32 llama8b 四个，v256_voxel qwen14b 两个；q128 到 q512，c512 到 c2048，h3 里有一个 batch 4）。脚本 `experiments/attn_probe/rank_rotation.py` 用 schedule proxy 给 ours 的全部方案打分，再把不旋转（`context_rotation` = 1）和旋转（> 1）两类中最好的几个分别仿真。6 个场景里 segment 旋转都没赢：不旋转最好方案的周期只有旋转最好方案的 0.37 到 0.74 倍。数据在各场景的 `rotation.json`（`best` 字段为两类的最好周期）。

## edit_check_20261129：attention 请求块、循环顺序、batch Q 旋转、segment 旋转（commit 6e811f9）

`edit/` 是新代码的端到端结果。旧代码（commit 6097920）的结果当时在一个已删除的 worktree 里跑，没有保留，下面的旧值来自当时的对比记录。tp/ours：v64 qwen14b decode 从 1.29 升到 1.40；v256_voxel qwen14b decode 从 1.57 升到 2.25；h3_l32 llama8b decode 基本不变，为 1.59；h3 prefill c512 为 1.77，c2048 为 1.64。

## dram_pure_20261129：纯旋转 dram 与 ours_norep 消融（commit 2aed83e）

dram 不允许任何复制：GEMM 的 A/B/C 都在整组上旋转，attention 固定 pc=1，decode 让 Q 按请求轮转并经 DRAM 落地。ours_norep 是 ours 关掉复制。所有结果都选周期最少的方案。目录里另有两个 `dram_rep` 运行，它们来自一个后来删掉的方法，而且是在已删除的 1% 平局规则下选出的，只作参考。

| 场景 | tp | dram | ours_norep | ours |
|---|---|---|---|---|
| h3_l32 llama8b decode b64 c512 | 168,759 | 235,035 | 114,899 | 105,882 |
| v64 qwen14b decode b64 c1024 | 154,909 | 218,766 | 122,243 | 110,605 |
| v256_voxel qwen14b decode b64 c1024 | 311,217 | 378,768 | 136,005 | 138,096 |
| h3_l32 llama8b prefill q512 c512 | 1,161,977 | 769,348 | 667,295 | 656,367 |
| h3_l32 llama8b prefill q512 c2048 | 1,190,461 | 845,277 | 730,583 | 725,926 |

| 场景 | dram / ours_norep（片上细粒度旋转） | ours_norep / ours（灵活复制） | tp / ours |
|---|---|---|---|
| h3 decode | 2.05 | 1.085 | 1.59 |
| v64 decode | 1.79 | 1.105 | 1.40 |
| v256 decode | 2.78 | 0.985 | 2.25 |
| h3 prefill c512 | 1.15 | 1.017 | 1.77 |
| h3 prefill c2048 | 1.16 | 1.006 | 1.64 |

- 收益主要来自片上细粒度旋转；灵活复制只在 h3 和 v64 decode 上有 8% 到 10%。
- v256 上 ours 比 ours_norep 慢 1.5%，原因是搜索误差：ours_norep 找到的 expand tile `(4,144,320)` 在 ours 更大的空间里被 proxy 短名单挤掉了。两者最终选中的方案都不复制。
- ours 选中方案的复制量很小：decode 0 到 0.6 MiB，prefill 40 到 56 MiB；tp 为 63 到 504 MiB。
- 纯旋转的 dram 在 decode 上比 tp 慢 1.22 到 1.41 倍，主要是因为不准复制很小的激活 A。
