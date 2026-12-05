#!/usr/bin/env bash
# First end-to-end trial on the 64-core chip (configs/chip.yaml): Qwen2.5-32B
# layer (hidden 5120 = 40 heads x 128, 8 KV heads, FFN 27648, 64 layers),
# 4k input / 4k output. Prefill: chunk 512 (batch 1); decode: batch 16/32/128.
# Methods tp and ours, one run at a time. Task files are kept so we can
# measure output size; each run's wall time and size go to timing.tsv.
set -u
ROOT=/data/minimax-dialogue/users/yudong/work/ATLAS-MICRO-2026
OUT=$ROOT/results/near_mem/e2e_c64_qwen32b_20261110
CHIP=$ROOT/experiments/e2e_c64/configs/chip.yaml
cd "$ROOT"; mkdir -p "$OUT"
echo -e "run\tseconds\texit\tsize\tfiles" >> "$OUT/timing.tsv"
for spec in 'prefill 1' 'decode 16' 'decode 32' 'decode 128'; do
  read -r phase batch <<< "$spec"
  for method in tp ours; do
    name=${phase}_b${batch}_${method}; out=$OUT/$name
    [ -f "$out/summary.json" ] && continue
    mkdir -p "$out"; start=$(date +%s)
    echo "=== $name $(date -Is) ===" > "$out/run.log"
    timeout --signal=TERM --kill-after=30s 10800s env OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 \
      nice -n 10 ionice -c3 .venv/bin/python -u -m frontend.near_mem.experiments.inference \
      --chip "$CHIP" --method "$method" --phase "$phase" --batch "$batch" --input 4096 --generate 4096 \
      --chunk 512 --layers 64 --query-heads 40 --kv-heads 8 --head-dim 128 --ffn 27648 \
      --budget 4 --tiles 2 --attention-budget 32 --width 64 --keep 8 --passes 2 --refine 3 \
      --tile-min 8 --workers 24 --deadline 7200 --output "$out" >> "$out/run.log" 2>&1
    rc=$?
    echo "=== exit=$rc $(date -Is) ===" >> "$out/run.log"
    echo -e "$name\t$(( $(date +%s)-start ))\t$rc\t$(du -sh "$out" | cut -f1)\t$(find "$out" -type f | wc -l)" >> "$OUT/timing.tsv"
  done
done
