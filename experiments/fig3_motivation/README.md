# Figure 3: sharing an input across cores

Motivation figure of §3 (`论文中文草稿.md`). One GEMM `Y = X·W`, split along
N over all P cores (`ps=(1,P,1)`): every core needs the whole activation X.
The four methods share that partition and differ only in how X reaches the
cores; each is a fixed structure of the shared compiler, so nothing in
`frontend/near_mem` changes.

| Method | Structure | Paper panel |
|---|---|---|
| `tp` | `a=(1,1)`: X replicated by the charged linear all-gather, `mnk`, native minimum tile | Fig. 2b |
| `dram` | `a=(1,P)`, `receive='dram_land'`: whole X segments land in the next core's DRAM | Fig. 2c |
| `t10` | `a=(1,P)`, `layout='global'`: on-chip ring over the fixed 2-D block layout, remote reads | Fig. 2d |
| `ours` | `a=(1,P)`, `sram_consume`: X segments stream through SRAM/NoC from local DRAM | Fig. 2e |

W and Y never move (`b=c=(1,1)`). Within its structure every method searches
tiles, loop orders, groups and layer orders: the shared proxy shortlists
`--budget` plans plus the best of each structural family, ATLAS simulates all
of them, and the fastest end-to-end is kept. Different from the main
evaluation, the partition and the shared tensor are fixed here on purpose; the
figure isolates where cross-core reuse happens, not which plan is best overall.

## Hardware

`hardware.py` writes the chips to `configs/dram<G>/c<P>/`: ATLAS chip totals
(122,880 MAC/cycle, 64 MiB SRAM, 512 B/cycle NoC bisection, 128 GiB DRAM)
split over P cores, so the compute bar is the same for every core count.
`--dram G` is the DRAM bandwidth per core at 16 cores in GB/s (ATLAS has
1000; the default 512 gives 8.2 TB/s per chip). Per core at G=512:

| P | mesh | MAC | SRAM | DRAM | flit |
|---|---|---|---|---|---|
| 4 | 2x2 | 30,720 | 16 MiB | 2 TB/s | 256 B |
| 16 | 4x4 | 7,680 | 4 MiB | 0.5 TB/s | 128 B |
| 64 | 8x8 | 1,920 | 1 MiB | 0.125 TB/s | 64 B |

## Run and plot

```bash
PYTHONPATH=. .venv/bin/python -m experiments.fig3_motivation.run --budget 32 --workers 48
PYTHONPATH=. .venv/bin/python -m experiments.fig3_motivation.plot m512_n6144_k4096_dram512
```

Options: `--shape M N K` (default 512 6144 4096, Llama-3-8B QKV over a
512-token chunk), `--cores`, `--methods`, `--dram`, `--tag`.

## Data

`data/<tag>/` is what the figure is drawn from and is kept:

- `cells.json`: one record per (method, cores) — e2e, busy cycles of the
  busiest core per resource (`compute`, `dram`, `noc`; the tp replica
  preparation is added to its DRAM and NoC and also given apart), DRAM/NoC
  bytes, SRAM use, the selected plan, its proxy rank, and run metadata
  (command, git head, budget, wall time);
- `measured.json`: every simulated plan with its proxy rank and e2e, to
  check that the budget was large enough;
- `fig3.pdf` / `fig3.png`.

Raw simulator directories are in `results/near_mem/fig3_<tag>/` (not versioned).

## Runs

Both runs: ATLAS chip totals over 4/16/64 cores (`--dram 1024`, the ATLAS
DRAM bandwidth), N = K = 4096 (Llama-3-8B output projection), budget 32.
Earlier exploratory runs were deleted.

| Tag | M | X split | Notes |
|---|---:|---|---|
| `m512_n4096_k4096_dram1024` | 512 | `k`: core i holds `X[:, k_i]` | |
| `m256_n4096_k4096_dram1024_xrow` | 256 | `m`: core i holds `X[m_i, :]` | 64-core T10: 12 of 32 plans measured, 20 killed by the memory guard; Janus re-selected with `collect.py --ours-weights-once` |

End-to-end kilocycles of `m256_n4096_k4096_dram1024_xrow` (compute about 35):

| P | Replication | DRAM passing | T10-style | Janus |
|---|---:|---:|---:|---:|
| 4 | 42 | 36 | 100 | 36 |
| 16 | 68 | 54 | 139 | 37 |
| 64 | 101 | 187 | 190 | 40 |

With X split along M, DRAM passing re-reads the local W once per step; the
W re-read does not scale with M while compute does, so M = 256 exposes it at
16 cores (with M = 512 it was still hidden under compute). Janus is shown
with a plan that reads W once (`--ours-weights-once`): on this compute-bound
shape its fastest plan re-reads W per rotation within 0.5% of end-to-end.

`run.py` guards every simulation (`--limit-gb`, default 8, and
`--sim-seconds`, default 1800): a plan over either limit is killed and
reported in `cells.json` `meta.failures`. It also resumes: plans already
measured in the raw folder are reused. `collect.py` re-condenses the raw runs
without simulating.
