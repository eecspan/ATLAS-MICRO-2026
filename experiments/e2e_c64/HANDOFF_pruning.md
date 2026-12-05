# 交接：搜索空间剪枝（小 tile 配置）分析

## 论文基本信息
- 题目方向：面向 3D 堆叠加速器的 LLM 推理编译器，方法名 **Janus**。
- 硬件：DRAM 堆叠在计算之上，每核有私有 DRAM 与 SRAM 两级存储，跨核走 2D mesh NoC，访存是 NUMA。
- 问题：算子跨核切分后，共享数据如何到达其他核。已有方法要么在 DRAM 中复制（TP），要么经 DRAM 轮转（dram），要么在片上轮转但不规划 DRAM 放置（T10），要么 all-gather（FlashGEMM）。
- Janus：数据只留在本地 DRAM，读进 SRAM 的 tile 在核内复用的同时经 NoC 传给其他核；用统一计划空间（放置 Ps、轮转 Pt、核内 tile/循环序）覆盖 GEMM 与融合 attention，并在算子边界联合选择放置。
- 摘要目标数字（不要求完全对上）：prefill 平均 1.7x、decode 平均 1.4x（相对代表性方法）。
- 文档：`/data/minimax-dialogue/users/yudong/work/Distributed_DRAM_SRAM/near_mem_gemm/docs/`（`论文中文草稿.md`、`论文故事线.md`、`约定.md`）。

## 代码
- 仓库 `/data/minimax-dialogue/users/yudong/work/ATLAS-MICRO-2026`，分支 `near-mem-evaluation`，`.venv/bin/python`，`PYTHONPATH=.`。
- 方法定义：`frontend/near_mem/methods.py`（tp / ours / dram / t10 / flash；atlas 仅为 tp 的校验）。
- 整层搜索：`frontend/near_mem/experiments/transformer.py`；推理口径：`frontend/near_mem/experiments/inference.py`。
- GEMM 空间：`frontend/near_mem/gemm/space.py`（`candidates`，`tile_min`）；attention 空间：`frontend/near_mem/model/attention.py`（`plans`）；attention proxy：`frontend/near_mem/model/attention_proxy.py`（`select`）。

## 搜索流程（所有方法相同，只是空间不同）
1. GEMM：proxy 扫方法的全空间，按结构族取前 `budget=4` 个族、每族 `tiles=2` 个 tile（graph 中实际每个 GEMM 约 2 个候选进入实测）。
2. attention：proxy 给方法的全部 attention 计划打分，取前 `attention_budget=32` 个并每个族补一个。
3. 每个候选单独送 ATLAS 实测（每个算子第一名必测完，其余在 deadline 一半前测，过时丢弃）。
4. ours/dram：对边界放置做 beam search，模拟 `keep=8` 个整图后坐标下降；tp/t10/flash：每个算子取实测最快，模拟一个整图。

## 这次观察到的问题（64 核芯片，Qwen2.5-32B 一层，prefill chunk 512）
- 芯片：`experiments/e2e_c64/configs/chip.yaml`（ATLAS 总资源分到 64 核，8x8 mesh，每核每方向 128 GB/s）。
- 运行脚本：`experiments/e2e_c64/run.sh`；数据：`results/near_mem/e2e_c64_qwen32b_20261110/`（**不要删**）。
- tp prefill 共 69 分钟、12 GB；时间主要花在 attention 单算子实测：
  - tp 的 attention 空间只有 24 个计划，预算 32 大于 24，proxy 实际**没有筛掉任何计划**，24 个全部实测。
  - `query_tile` 来自 `plans()` 里固定的 `(1,4,8,16,32,64,128)`。tile=1 的计划单次模拟 43 分钟/720 MB，另两个到截止未完成（0.9～1.4 GB），tile=4 要 5～10 分钟；这些计划的 cycles 也是好计划的 2～10 倍。
  - 好计划（tile 32/64）单次 10～60 s。
  - GEMM 候选单次 15～330 s，整层模拟约 9 分钟。
- ours prefill 跑了约 50 分钟仍在单算子阶段，被中止（ours 有轮转，attention 空间更大）。
- 每个 attention 候选的耗时、cycles、大小可以从 `prefill_b1_tp/prefill/attention/<plan>/` 下 `operators.yaml` 与 `result.json` 的修改时间差和 `result.json` 得到；目录名格式 `pq_pc_tq_kv_qs_ks_output_dataflow_placed`。

## 想做的事
现在的代码在换模型、换芯片配置时容易失控，我们认为本质是空间里保留了太多明显不合理的小 tile 配置（attention 的 query tile 1/4，可能还有 GEMM 的小 tile、过细的 kv tile 等），proxy 预算又可能大于空间本身，导致几乎不筛选。请：
1. 分析各方法（GEMM 与 attention）实际枚举出多少计划、proxy 筛掉多少、哪些计划模拟代价高且明显不优，并检查 proxy 排名是否与实测一致（可以用已有数据）。
2. 提出与硬件相关、而不是写死数字的剪枝规则（例如 tile 的下限按 MAC 阵列/SRAM 带宽/flit 大小/行缓冲推导，attention 的 query tile×GQA 组 ≥ 某个最小行数），对所有方法统一生效以保证公平。
3. 检查预算参数（`budget`、`tiles`、`attention_budget`、deadline）在不同规模下是否合理，必要时改成按空间大小或按 proxy 差距截断。
4. 改动要保持现有测试通过（`tests/near_mem`），在 16 核 ATLAS 的已有实验口径下结果不应明显变差；先给方案，确认后再改。

## 约束
- 不能卡开发机：并发 ≤ 16～24，用 `nice -n 10 ionice -c3`，后台用 `setsid nohup … & disown`；不要递归 grep 整个 `results/`（约 180 GB）。
- 结果写 JuiceFS 上的 `results/`，不要写 `/tmp` 或家目录；`rm -rf` 被禁用，用 `find … -delete`。
- commit / push 需用户明确同意。
