#!/bin/bash
# simulate.sh CHIP MODEL MODE BATCH CONTEXT METHOD WORKERS [QUERIES]
cd /data/minimax-dialogue/users/yudong/work/ATLAS-MICRO-2026
CHIP=$1 MODEL=$2 MODE=$3 B=$4 C=$5 M=$6 W=${7:-4} Q=${8:-1}
case $MODEL in
 llama3b) S="--query-heads 24 --kv-heads 8 --head-dim 128 --ffn 8192";;
 llama8b) S="--query-heads 32 --kv-heads 8 --head-dim 128 --ffn 14336";;
 qwen7b) S="--query-heads 28 --kv-heads 4 --head-dim 128 --ffn 18944";;
 qwen14b) S="--query-heads 40 --kv-heads 8 --head-dim 128 --ffn 13824";;
 qwen32b) S="--query-heads 40 --kv-heads 8 --head-dim 128 --ffn 27648";;
esac
OUT=results/near_mem/hw_search_20261118/sim/$CHIP/${MODEL}_q${Q}_b${B}_c${C}/$M
mkdir -p $OUT
[ -f $OUT/run/summary.json ] && exit 0
# Prefill: --mode prefill uses queries=context; pass the chunk via --context and the prefix via a patched Workload.
if [ "$MODE" = prefill ]; then
  nice -n 10 ionice -c3 env PYTHONPATH=.:simulator OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 .venv/bin/python -u -c "
import sys
from frontend.near_mem.experiments import transformer as T
from frontend.near_mem.model.transformer import Workload
w=Workload($B,$Q,$C,*[int(x) for x in '$S'.split()[1::2]])
T.run(w,'experiments/hw_search/configs/$CHIP/chip.yaml','$OUT/run','$M',workers=$W,keep=8)
" > $OUT/run.log 2>&1
else
  nice -n 10 ionice -c3 env PYTHONPATH=.:simulator OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 .venv/bin/python -u -m frontend.near_mem.experiments.transformer \
    --chip experiments/hw_search/configs/$CHIP/chip.yaml --output $OUT/run --mode decode --method $M --batch $B --context $C $S --workers $W --keep 8 > $OUT/run.log 2>&1
fi
find $OUT/run -name 'core_*.yaml' -delete
