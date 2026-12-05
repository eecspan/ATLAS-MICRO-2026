This batch compares ours, tp, dram, t10, and flash on the same current mesh64
configuration and source snapshot, with 16 workers and keep=8, serially.

The workload matches the historical Qwen32B prefill shape: batch 1, prompt
4096, chunk 512, 40 query heads, 8 KV heads, dimension 128, FFN 27648.
The inference protocol simulates a representative layer (512 queries and
context 2304), then scales by 8 chunks and 64 layers.

The 20261110 historical TP run used experiments/e2e_c64/configs/chip.yaml
(1024 KiB SRAM/core and 128-byte flits). This batch uses the current standard
mesh64 (256 KiB SRAM/core and 64-byte flits). Thus historical 2554128 layer
cycles and 4134 seconds are contextual references, not a matched-hardware
speedup baseline. Other hardware configuration differences must also be
accounted for before comparing those runs.

Premature input cleanup corrupted all three 20261116 Qwen32B batches.
Their results, including 630621 cycles, are excluded. This batch preserves
all task inputs throughout each method's execution and validates per-operator
FLOPs before reporting results or deleting task YAML. Result/graph JSON and
simulator logs remain available after cleanup.

During T10 simulation, eight concurrent simulator processes approached
900 GiB summed RSS and available system memory fell toward 200 GiB.
Six existing simulator processes were paused with SIGSTOP, then resumed
with SIGCONT as slots became available, allowing two to progress at a time.
All eight candidates and inputs were retained. No search budget was changed.
T10 wall time includes resource-throttling pauses and must be labeled as such.
The intervention is recorded in t10_memory_throttle.jsonl.

Flash generated about 108 GiB of task YAML for its eight final candidates.
To avoid repeating the T10 memory-pressure peak, it also finished candidates
two at a time using pause/resume, starting during input loading while ample
system memory remained. All eight candidates are retained. Its wall time
includes these pauses; see flash_memory_throttle.jsonl.

After measuring only about 18 GiB combined RSS for the two active Flash
simulator processes with about 921 GiB system memory available, concurrency
was increased from two to four to avoid over-throttling based on file size.
With about 721 GiB system memory still available, all eight simulations
were subsequently resumed. Their resource-control pauses remain included
in wall time and recorded in the throttle log.

When available memory again fell toward 239 GiB, Flash was limited to four
active simulators. The inner 7200-second subprocess wait includes time
paused for resource control. Dedicated waiting executor workers were paused
until their simulator children exited to avoid an inner timeout caused by
those pauses; the inference process and outer 14400-second timeout were not
paused. The intervention is recorded in flash_wait_extension.jsonl.
