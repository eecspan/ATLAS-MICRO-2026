# Qwen32B prefill on current mesh64

All reported results passed per-operator and total FLOP validation.
Hardware: 64 cores, 256 KiB SRAM/core, 64-byte flits; 16 workers, keep=8, serial methods.
Workload: prompt 4096, chunk 512, 40 query heads, 8 KV heads, head dimension 128, FFN 27648.
The representative layer has 512 queries and context 2304. Total cycles scale it by 8 chunks × 64 layers.

| Method | Layer cycles | Speedup vs TP | Wall seconds | Search seconds | Simulation seconds | Simulated graphs |
|---|---:|---:|---:|---:|---:|---:|
| ours | 2,474,144 | 1.707x | 2349 | 1437 | 911 | 8 |
| tp | 4,222,857 | 1.000x | 1925 | 463 | 1462 | 8 |
| dram | 2,888,361 | 1.462x | 3011 | 2347 | 663 | 8 |
| t10 | 4,681,340 | 0.902x | 4699 | 1405 | 3293 | 8 |
| flash | 14,144,329 | 0.299x | 12013 | 720 | 11276 | 8 |

Resource and cleanup observations (RSS is the sampled sum, not unique physical memory):

| Method | Peak sampled RSS GiB | Task GiB deleted after validation | Task files remaining |
|---|---:|---:|---:|
| ours | 205.7 | 2.07 | 0 |
| tp | 143.2 | 3.29 | 0 |
| dram | 734.1 | 3.48 | 0 |
| t10 | 903.0 | 3.43 | 0 |
| flash | 945.9 | 17.96 | 0 |

Historical 20261110 TP used 1024 KiB SRAM/core and 128-byte flits. Its 2,554,128 cycles and 4134 seconds are not a matched-hardware performance baseline. See COMPARISON_NOTES.md.
The three corrupted 20261116 Qwen32B runs are excluded. This batch retained inputs during simulation.
Stage clocks and validation counts are in validated_report.json. Results, graph metadata, logs and the code snapshot are retained.

T10 initially simulated 8 candidates concurrently. When available system memory dropped to about 200 GiB, six simulator processes were paused and the remaining candidates finished two at a time. All eight candidates were retained; T10 wall time includes these pauses and is not an equal-concurrency runtime comparison. Signals and timestamps are recorded in t10_memory_throttle.jsonl.

Flash initially used two active simulations after its generated task files reached about 108 GiB, then increased to four and back to eight as measured system memory remained ample, and later returned to four as memory grew. This memory limit preserved all candidates; Flash wall time includes pauses. See flash_memory_throttle.jsonl.

Flash inner simulator wait deadlines were extended after resource-control pauses: only the executor processes waiting for simulator subprocesses were paused until those children exited. The outer four-hour method timeout remained active. See flash_wait_extension.jsonl.

The one-hour search deadline flag is true for t10, flash. All eight selected graphs still completed for each method: the protocol lets already-started simulations finish. These are complete measurements, not truncated candidate sets.

Completed methods: 5/5. Validated graphs: 40. Per-operator plus total FLOP checks: 689. Task YAML removed after validation: 30.24 GiB (logical bytes).
