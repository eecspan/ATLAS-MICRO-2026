# Proxy and nomination changes, 2026-11-14

Scope: proxy and nomination only. The three compiler capabilities, the
standalone simulation of every proposal, the beam/descent settings and all
simulation budgets are unchanged. Offline analysis lives in
`results/near_mem/proxy_step_20261114/` (scripts + json; nothing simulated
there except two whole graphs, see below).

## 1. Coarse GEMM proxy (`gemm/space.py`)

Data: 848 distinct standalone GEMM measurements of the six
`e2e_three_optimizations_20261112/*/search_current` runs plus the
schedule-nomination audit, all with the current compiler.

Two step-level terms the whole-operator `max(...)` missed:

- **Tile windows at their real burst offset.** `Proxy.tile` charged every
  window as if it started on a burst boundary. Windows of e.g. 112 columns
  start mid-burst for half the positions and touch one more burst per line.
  The cost is now the mean over the tensor's window positions (`offsets`,
  closed form). No parameter.
- **Pipeline prologue/epilogue.** The first compute waits for its operands
  (a rotating tensor's resident panel, else one tile) and the last C store
  follows the last compute; neither hides under compute. A DRAM-bound
  pipeline ends one step after its last access. `lower()` adds the same terms
  at the least resident panels, so bound pruning stays exact (29k random
  plans of ours/dram/t10 on 16/64 cores: 0 violations).

Effect on the coarse stage's job (does the fine-best survive a coarse cut?),
1024-plan exact coarse pools of six GEMMs, all fine-scored
(`recall_report.py`): loss of the coarse top-K w.r.t. the fine best

| case | old K=16 / 32 | new K=16 / 32 | old / new rank of fine best |
|---|---|---|---|
| atlas d64 qkv | 1.051 / 1.051 | 1.000 / 1.000 | 761 / 4 |
| atlas p contract | 1.003 / 1.003 | 1.006 / 1.006 | 208 / 254 |
| atlas d16 output | 1.000 / 1.000 | 1.000 / 1.000 | 14 / 6 |
| mesh64 d16 qkv | 1.011 / 1.011 | 1.011 / 1.011 | 110 / 48 |
| mesh64 d64 output | 1.054 / 1.049 | 1.010 / 1.010 | 166 / 94 |
| mesh64 p contract | 1.104 / 1.000 | 1.000 / 1.000 | 648 / 48 |

Against the 848 measurements: measured/proxy median 1.113 -> 1.049; mean
top-1 loss per operator 1.075 -> 1.072 (the coarse score is a filter, the
compiled score ranks: its top-1 loss is 1.004). Scan time +10–35 % (more
plans pass the bound since scores are higher, e.g. mesh64 p contract
397 s -> 482 s single process).

Tried and not kept: an explicit loop-nest "runs" model (no better than the
fill/drain term), epoch-boundary panel exposure (no effect).

## 2. Joint proxy nomination (`experiments/transformer.py`)

Layout classes cannot be retained over the whole space: shells alone give
1364 (16 cores) to 8164 (64 cores) distinct (A, C) layouts per GEMM
(`layout_classes.py`). They are retained from the compiled pool instead:

1. `propose_gemm(pool=...)` returns every compiled pool plan with its score
   and its (A, C) layouts, plus the transposed twin of each structural
   family's best plan.
2. `nominate_joint`: per GEMM and distinct (A, C) layout, the plan of least
   compiled score (exact: a GEMM meets its neighbours only through those
   layouts). Output contracts of each layout's best plan are compiled too.
   Attention: the attention-proxy shortlist, scored by `ScheduleProxy`.
3. Beam (same width/keep) over compiled operator scores + compiled edges
   (below). The GEMM options of its `keep` best graphs that the kernel-ranked
   proposals miss join the proposals (as sharded plans; the existing output
   expansion and standalone simulation follow). Typically +0–2 per point.

Nothing here simulates.

## 3. Compiled layout edges (`model/transformer.relayout`)

`Proxy.edge` (per phase busiest port) under-estimated conversions by
1.3–15x (median per edge type), so the joint search favoured edge-heavy
graphs: the regressed atlas prefill graph had 70k cycles of edge proxy and
107k cycles of layout spans in its measured graph.
An edge is now the conversion `Graph.convert` really emits, scored by
`ScheduleProxy` (`Edges`, cached by port layouts; the beam prepares each
step's new edges in parallel). Span/fine median per edge type 0.3–1.6, most
0.9–1.2; the remaining errors are attention-Q/O edges on mesh64 that overlap
in the graph. `Chain` (standalone measured nodes) uses the same edges.
`tasks.transfers` got an exact fast path (skip sources that miss the target,
cache the per-core source order): 3–4x faster conversions, identical result.

## 4. Layout-dependent RMSNorms

Each RMSNorm keeps its producer's layout (`kernels.rmsnorm`): column shards
reduce row statistics across cores. Neither `Chain` nor the joint proxy
charged it. On mesh64 prefill the first joint-proxy top graph lost 3.9 %
almost entirely there (norm_attention 23k vs 5k, norm_ffn 29k vs 8k cycles).
`norms`/`norm_score` now charge both RMSNorms on their compiled tasks, with
the operator whose output they read (`contract.C`, `output.C`).

## Evidence that compiled whole-graph scores rank whole graphs

All simulated whole graphs of the six reference runs plus the two
joint-proxy top graphs simulated here, rescored with compiled nodes, edges
and RMSNorms only (`graph_eval.py`); loss = measured cycles of the proxy's
best / best measured:

| point | graphs | pair agreement | top-1 loss | top-3 loss |
|---|---|---|---|---|
| atlas d16 | 21 | 0.86 | 1.0055 | 1.0020 |
| atlas d64 | 22 | 0.77 | 1.0154 | 1.0031 |
| atlas p | 35 | 0.81 | 1.0000 | 1.0000 |
| mesh64 d16 | 22 | 0.73 | 1.0058 | 1.0045 |
| mesh64 d64 | 34 | 0.87 | 1.0021 | 1.0000 |
| mesh64 p | 23 | 0.87 | 1.0000 | 1.0000 |

Measured/proxy stays within 1.015–1.08. The proxy is not exact and is not
meant to pick one graph: the useful property is that the best measured graph
is among its first few, so a handful of whole-graph simulations decide.

Direct checks (selection without any simulation):
- atlas prefill: joint-proxy top graph measures **1,004,478** cycles, against
  1,103,100 of the reference search and 1,054,038 best known (-4.7 %).
- mesh64 prefill (before RMSNorms were charged): 1,141,794 against 1,099,042
  best known; with RMSNorms that graph ranks 5th and the best known 1st.

## Cost (8 workers, shared machine, load ~54)

| point | scan | compile + rank (pool + twins) | joint nomination |
|---|---|---|---|
| atlas d64 | 28 s | 72 s | 36 s |
| atlas p | 139 s | 104 s | 7 s |
| mesh64 d64 | 58 s | 282 s | 131 s |
| mesh64 p | 277 s | 1199 s* | 310 s |

\* before twins were limited to each family's best plan (was: every pool plan)
and before RMSNorms were charged; the E2E run records the current timings.

## E2E

`experiments/e2e_c64/run_layout_nomination.py` (docstring has the launch
lines): same six points, workload, budgets, 16 workers and deadline as
`compare_optimizations.py`; reports the new search next to the reference
search and the best known configuration (`vs_best_known`).
