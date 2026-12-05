# Compiled GEMM nomination

## Scope

The three compiler capabilities remain enabled. The only search change is GEMM
nomination: cheap analytic scan -> bounded compilation and schedule-proxy ranking
-> the existing standalone simulator measurements -> the existing graph search
and whole-graph measurements. Attention nomination, output-contract expansion,
layout-family definition, twin-orientation policy, beam/descent settings and
simulation-budget parameters are unchanged. Native ATLAS tuning is unchanged;
the shared compiled nomination path applies to the general-compiler methods.

No proxy replaces `Chain.measure`, no old-schedule fallback is added, and no
per-shape coefficient or model switch is used.

## Bounded compilation

`GEMM_COARSE_FACTOR = 4` expands **both** structural-family and within-family
budgets. This is up to 16 times the old base pool, not four times its total
size. With `budget=4, tiles=2`, each of the two coarse scoring channels retains
16 families with 8 candidates each: their union has at most 256 candidates.
Only this union is compiled. Millions of enumerated plans are not compiled.

Both stages retain the existing two scoring channels: kernel latency, and
kernel latency plus single-copy distribution cost. The fine kernel cost uses
the same placed-input operator graph as standalone measurement, including fused
gate/RoPE work. It models per-core work, prefetch/use deadlines, receive
dependencies, XY-link/endpoint service, and the existing calibrated DRAM service.
It does not call the simulator, emulate flit/credit arbitration, or use a new
white-box DRAM controller model.

Fine ranking reduces back to the original family/tile budgets. As before, twins
are appended afterward and output contracts are expanded later. Actual simulator
counts can differ after union/deduplication even though all budget parameters
stay fixed. Mesh twins are not independently fine-ranked in this change.

Coarse lower-bound pruning remains valid **only for the coarse scan**. No such
bound is used to prune the fine stage. This is a heuristic two-stage search,
not an exact top-k search under the compiled score. A good family outside the
coarse pool cannot be recovered.

`nomination.json` records pool sizes, both scores, per-candidate compile/proxy
times and selected flags before standalone simulations begin. `search.json`
also retains this information along with actual measured counts. Compilation
timings in the candidate records are process wall times, not CPU-time counters.

## Qualification on 2026-11-13

Artifacts: `results/near_mem/schedule_nomination_20261113/`.

55 targeted tests pass: event-model tests, nomination budgets and serial/parallel
determinism, shared general-compiler methods, coarse pruning, and unchanged
standalone/output-contract measurement. Test output is `tests_final.log`.

The audit reconstructs the old shortlist from the expanded pool and asserts
exact equality with the previous run, including order. It then measures the
union of old/new shortlists. Historical results are reused only after checking
hardware, compiler/runtime and simulator binary hashes. The expanded pool is
**not** exhaustively simulated; the comparison does not establish a global
optimum or full-pool recall.

| atlas decode-64 operator | Old shortlist best | New shortlist best | Change | Old/new candidates |
| --- | ---: | ---: | ---: | ---: |
| QKV | 14,512 | 13,626 | -6.11% | 32 / 28 |
| Output | 9,730 | 9,244 | -4.99% | 32 / 28 |

Each pool contains 256 compiled candidates. Coarse scan plus fine nomination
takes 36.1 s for QKV and 21.8 s for output on this run. The 120-candidate union
reuses 64 simulations and runs 56 new ones; their task YAMLs are removed after
successful completion. These are two operators of one workload, not a broad
independent ranking benchmark. The pre-three-optimization winning families
are still absent from both expanded pools: improvements do not mean all
previously missed plans have been recovered.

The prior event-model exploration also found that better absolute latency
error does not uniformly improve top-1 mode selection. This integration is
motivated by the measured **shortlist** results, with standalone simulation
still correcting ranking errors within the shortlist. It does not claim to
resolve the previously identified NoC-contention regression.

### End-to-end atlas decode-64

With all three compiler capabilities enabled in both runs and all search-budget
parameters unchanged, cycles improve from **201,348 to 194,317 (-3.49%)**. The
pre-three-optimization reference was 194,910; the new result is 0.30% below it.
This is one workload/hardware point, not evidence that prefill or mesh64
regressions are resolved.

The new run takes **579.4 s with four nice +10 workers**. The previous 346.0 s
used sixteen workers and is not a valid wall-time speedup comparison. The four
GEMM fine-refinement stages total 25.0 s wall time, excluding the preceding
parallel coarse scans; they compile 1,016 candidates, not the 1,104,463 plans
scored cheaply. Standalone simulation is retained: 96 GEMM choices plus five
attention choices, versus 128 plus five previously. The reduction comes from
the existing union/deduplication rules, not lower budget parameters. There are
22 distinct whole-graph simulations (23 report rows, one cache reuse).

`e2e_d64/comparison.json` records this comparison; `search.json`, `summary.json`,
`nomination.json`, result/log files and source snapshots are retained. The
runner removes 7,088 completed task YAMLs (about 290 MB); none remain in this run.

## Reproduction

Use at most four workers and low process priority, including for builds.

```bash
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 nice -n 10 .venv/bin/python \
  experiments/e2e_c64/audit_schedule_nomination.py \
  --output results/near_mem/schedule_nomination_rerun/audit_d64 --workers 4

OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 nice -n 10 .venv/bin/python \
  experiments/e2e_c64/run_schedule_nomination.py \
  --output results/near_mem/schedule_nomination_rerun/e2e_d64 --workers 4
```

The end-to-end runner takes the previous workload and search parameters without
changing them, records source snapshots, and periodically removes task YAMLs
only for finished simulations. Prior wall time used a different worker count,
so the runner explicitly does not label that wall-time comparison a speedup.
