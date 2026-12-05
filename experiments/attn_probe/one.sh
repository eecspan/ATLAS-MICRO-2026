#!/bin/bash
# one.sh CHIP MODEL BATCH QUERIES CONTEXT METHOD LAYOUT
cd /data/minimax-dialogue/users/yudong/work/ATLAS-MICRO-2026
OUT=${OUTROOT:-results/near_mem/attn_probe_20261125}/$1/${2}_q${4}_b${3}_c${5}/$7/$6
mkdir -p $OUT
[ -f $OUT/run/summary.json ] && exit 0
T0=$(date +%s)
nice -n 10 ionice -c3 env PYTHONPATH=.:simulator OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 \
  .venv/bin/python -u -m experiments.attn_probe.run $1 $2 $3 $4 $5 $6 $7 $OUT 8 > $OUT/run.log 2>&1
echo "$(date +%H:%M:%S) exit $? $(( $(date +%s) - T0 ))s $OUT"
