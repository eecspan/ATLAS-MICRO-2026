"""Rebuild ``data/<tag>/cells.json`` from the raw runs of ``run.py`` (no simulation).

Used for an interrupted run (finished simulations stay on disk with the
distribution charged) and to re-select plans: with ``--ours-weights-once``
Janus takes its fastest measured plan among those reading each core's W from
DRAM exactly once, the plan Figure 2e draws, instead of its fastest overall.
Compute-bound shapes otherwise favour plans that re-read W once per rotation
within the end-to-end noise. Proxy ranks are not recovered (``None``).
"""
import argparse
import json
from pathlib import Path

from frontend.near_mem.gemm.plan import Problem, load
from frontend.near_mem.gemm.space import transfers
from frontend.near_mem.sim import ROOT

from .hardware import HERE
from .run import METHODS, condense, git_state


def weight_passes(problem, plan):
    """How many times a core reads its local W from DRAM."""
    plan = load(plan); t = transfers(problem, plan)
    return t['B'][0]*plan.tile[2]*plan.tile[1]/(problem.k*problem.n/plan.cores)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('tag', help='raw folder results/near_mem/fig3_<tag>')
    ap.add_argument('--shape', type=int, nargs=3, required=True, metavar=('M', 'N', 'K'))
    ap.add_argument('--dram', type=int, required=True)
    ap.add_argument('--sram', type=int, default=4096, help='SRAM KiB per core at 16 cores, as run.py')
    ap.add_argument('--split', choices=('k', 'm'), default='k')
    ap.add_argument('--budget', type=int, default=32, help='simulations planned per cell')
    ap.add_argument('--ours-weights-once', action='store_true', help='Janus: fastest plan reading W once')
    a = ap.parse_args()
    raw = ROOT/'results/near_mem'/f'fig3_{a.tag}'; problem = Problem(*a.shape)
    records = []; measured = []; status = []
    for folder in sorted(raw.glob('c*/*/runs')):
        cores = int(folder.parts[-3][1:]); method = folder.parts[-2]
        rows = []
        for run in sorted(folder.iterdir()):
            result = run/'result.json'
            if not result.exists():
                continue
            r = json.loads(result.read_text())
            if 'kernel_cycles' not in r:  # kernel finished, distribution not yet charged
                continue
            plan = json.loads((run/'manifest.json').read_text())['plan']
            rows.append(dict(result=r, plan=plan, path=str(run)))
        status.append(dict(cores=cores, method=method, measured=len(rows), planned=a.budget))
        if not rows:
            continue
        for row in rows:
            measured.append(dict(method=method, cores=cores, proxy_rank=None, e2e=row['result']['e2e_cycles'],
                                 plan=row['plan']))
        pool = rows
        if a.ours_weights_once and method == 'ours':
            pool = [r for r in rows if weight_passes(problem, r['plan']) < 1.01] or rows
        best = min(pool, key=lambda x: x['result']['e2e_cycles'])
        chip = HERE/'configs'/(f'dram{a.dram}' + (f'_sram{a.sram}' if a.sram != 4096 else ''))/f'c{cores}'/'chip.yaml'
        records.append(condense(best, None, None, len(rows), chip, cores, method, problem))
    meta = dict(command='collect.py', shape=a.shape, cores=sorted({s['cores'] for s in status}),
                dram_gbps_per_core_at_16=a.dram, sram_kib_per_core_at_16=a.sram, split=a.split, budget=a.budget, seconds=0, raw=str(raw),
                ours_weights_once=a.ours_weights_once,
                git=git_state(), status=status, partial=any(s['measured'] < s['planned'] for s in status)
                or len(status) < 3*len(METHODS))
    data = HERE/'data'/a.tag; data.mkdir(parents=True, exist_ok=True)
    (data/'cells.json').write_text(json.dumps(dict(meta=meta, cells=records), indent=1))
    (data/'measured.json').write_text(json.dumps(measured, indent=1))
    for s in status:
        print(f"c{s['cores']:<2} {s['method']:4} {s['measured']}/{s['planned']}")
    print(f'data: {data}')


if __name__ == '__main__':
    main()
