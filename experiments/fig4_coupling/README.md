# Figure 4b: the best plan shifts from decode to chunked prefill

One Llama-3-8B projection `Y = X W` over token counts M, each method the
registered single-GEMM search (`frontend.near_mem.experiments.gemm`: proxy
shortlist of `--budget` plans, ATLAS measures them, fastest kept). Nothing in
`frontend/near_mem` changes; variants are defined in `run.py`:

| Method | Space |
|---|---|
| `tp`, `local`, `flash`, `ours` | registered methods |
| `ours_<loop>` | ours with the intra-core loop order fixed (group / passing position still searched) |
| `ours_dec` | ours fixed to the decode structure: K split over all cores, partial Y passed |
| `ours_pre` | ours fixed to the prefill structure: N split over all cores, X passed |
| `ours_inner` | ours with the passing loop innermost (group (1,1,1)) |

```bash
PYTHONPATH=. .venv/bin/python -m experiments.fig4_coupling.run --tag qkv_atlas \
  --chip experiments/fig3_motivation/configs/dram1024/c16/chip.yaml --n 6144 --k 4096 \
  --ms 16 32 64 128 256 512 1024 2048 --methods tp local flash ours ours_dec ours_pre ours_inner --budget 32
PYTHONPATH=. .venv/bin/python -m experiments.fig4_coupling.summary qkv_atlas
```

Tags: `*_atlas` = 16-core ATLAS chip of Fig. 3 (4 MiB SRAM, 1 TB/s DRAM per
core; used in the paper); `*_main`, `*_var`, `*_big` = `near_mem/main` (1 MiB
SRAM, 0.5 TB/s). `qkv` = (N, K) = (6144, 4096), `up` = (14336, 4096).
Further tags (tp/flash/ours only): `o_*` = (4096, 4096), `down_*` = (4096, 14336); `*_atlas64` = 64-core
ATLAS chip of Fig. 3, `*_mesh64` = `near_mem/mesh64`.

**Figure: `3D-compiler/figure_sketches/fig4b.py` reads `data/qkv_atlas/cells.json`** (QKV on the 16-core
ATLAS chip of Fig. 3, M = 8 .. 512): FlashGEMM 0.90 / 0.85x of TP at M = 8 / 16, above TP from M = 32 (up to
1.35x); Janus 1.34-1.63x, split K (pass partial Y) at M <= 16, split N (pass X) from M = 32 (M = 8 is a
2 x 8 N x K split, drawn as split K). Chosen over `down_main` (main chip: larger margins) so that Fig. 3
and Fig. 4 share the ATLAS chip; the main-chip results are kept for the evaluation.

Earlier findings (qkv_atlas, speedup over tp, M = 16 .. 512): Janus 1.59-1.63;
FlashGEMM 0.85 -> 1.35; no passing ~1.22; prefill structure fixed 1.14 at
M = 16; decode structure fixed 1.55 at prefill. Fixing the loop order or the
passing position changes Janus by at most ~3% on these shapes (main chip
included), so the Fig. 4a trade-off is not shown quantitatively.
