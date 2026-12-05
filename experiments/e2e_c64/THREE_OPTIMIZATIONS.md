# Three-optimization E2E check

Runner: `compare_optimizations.py`. This does not change production scheduling
or add a fallback/search dimension.

The six cases are atlas/mesh64 x decode batch 16/decode batch 64/prefill.
Workloads and search budgets match `search_speed_20261107/after2`: hidden 4096,
FFN 14336, 32 query heads, 8 KV heads, head dimension 128, input 2048,
generation 256, prefill chunk 512. One representative full Transformer layer
is simulated; inference totals scale that layer by the number of steps.

For each case, retain four numbers:

- `historical`: previously recorded best full-layer cycles (reference only).
- `fixed_old`: the historical best configuration, remeasured with the current
  simulator/common code and the pre-optimization `HEAD` GEMM compiler.
- `fixed_current`: the same configuration and backend with all three compiler
  optimizations. This pair isolates the scheduling change for the fixed plan.
- `search_current`: a fresh full search using the current compiler and proxy.
  Its ratio to `fixed_old` includes candidate selection/proxy changes, not just
  the three scheduling optimizations. It is not a fresh old-version search.

Historical simulator binary hashes differ from current binaries, so historical
cycles alone are not a controlled baseline. Old selected configurations and
search summaries are copied without changing the original experiment.

Source/config snapshots are created at preparation time. The old-schedule
snapshot differs only in `gemm/compiler.py`; no production files are reverted.
Backend libraries are shared, hash-pinned, and checked before each job. Do not
rebuild the simulator during a run. Only one case/job runs at a time, with at
most 16 search workers. Each search has the historical 3600-second deadline
and a 7200-second outer timeout. Deadline-hit results are marked in the report.

Example launch from the repository root:

```bash
OUT=results/near_mem/e2e_three_optimizations_20261112
.venv/bin/python experiments/e2e_c64/compare_optimizations.py --output "$OUT" --prepare-only
setsid nohup nice -n 10 ionice -c3 .venv/bin/python -u \
  experiments/e2e_c64/compare_optimizations.py --output "$OUT" \
  > "$OUT/driver.log" 2>&1 < /dev/null &
echo $! > "$OUT/driver.pid"
```

Progress: `status.json`, `driver.log`, and each job's `run.log`/`status.json`.
Results: `comparison.tsv` and `comparison.json`, updated after every job.
Speedups are `fixed_old / new`, so greater than one is better.

Every 30 seconds, per-core task YAMLs are deleted only for simulations that
have written `result.json`. After a job exits, remaining per-core task YAMLs
are deleted as well. Configuration/placement/graph/result JSONs, search
summaries, measurements, logs, code snapshots and cleanup byte counts remain.
Cleanup is restricted to this new experiment; historical data is untouched.
