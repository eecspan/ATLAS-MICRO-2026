#!/bin/bash
# edit_check.sh VERSION CHIP MODEL BATCH QUERIES CONTEXT METHOD
# VERSION head runs the committed frontend from a worktree; edit runs the working tree.
MAIN=/data/minimax-dialogue/users/yudong/work/ATLAS-MICRO-2026
WT=/data/minimax-dialogue/users/yudong/work/atlas_head_wt
# Python puts the working directory first on sys.path, so run each version from its own tree.
if [ "$1" = head ]; then cd $WT; PP=$WT:$MAIN/simulator:$MAIN; else cd $MAIN; PP=$MAIN:$MAIN/simulator; fi
OUT=${ROOT:-$MAIN/results/near_mem/edit_check_20261129}/$1/$2/${3}_q${5}_b${4}_c${6}/$7
mkdir -p $OUT
[ -f $OUT/run/summary.json ] && exit 0
T0=$(date +%s)
nice -n 10 ionice -c3 env PYTHONPATH=$PP OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 \
  $MAIN/.venv/bin/python -u -m experiments.attn_probe.run $2 $3 $4 $5 $6 $7 token $OUT 8 > $OUT/run.log 2>&1
RC=$?
# run.py drops per-core programs only on success; failed runs keep gigabytes.
[ -d $OUT/run ] && find $OUT/run -name 'core_*.yaml' -delete
echo "$(date +%H:%M:%S) exit $RC $(( $(date +%s) - T0 ))s $OUT"
