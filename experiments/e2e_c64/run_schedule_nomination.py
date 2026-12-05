"""One unchanged-budget end-to-end search with compiled GEMM nomination.

Reuse the previous workload/budgets, run at most four workers, and remove bulky
task YAMLs only after their enclosing simulation has written its result.
"""
import argparse
import json
from pathlib import Path
import shutil
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from experiments.e2e_c64.audit_schedule_nomination import BASE, check_reuse
from experiments.e2e_c64.compare_optimizations import cleanup
from frontend.near_mem.experiments.transformer import run
from frontend.near_mem.model.transformer import Workload
from frontend.near_mem.sim import dump


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--point', choices=['d64', 'p'], default='d64')
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--workers', type=int, choices=range(1, 5), default=4)
    p.add_argument('--child', action='store_true', help=argparse.SUPPRESS)
    args = p.parse_args(); out = args.output.resolve()
    mode = 'prefill' if args.point == 'p' else 'decode'
    reference = BASE/'atlas'/args.point/'search_current'/mode
    prior = json.loads((reference/'summary.json').read_text())
    search = json.loads((reference/'search.json').read_text())
    chip = ROOT/'configs/architecture/chip/cloud/stratum/atlas.yaml'
    settings = {k: search[k] for k in ('budget', 'tiles', 'passes', 'width', 'keep', 'refine')}
    settings['attention_budget'] = search['attention']['proxy_budget']
    if args.child:
        run(Workload(**prior['workload']), chip, out, workers=args.workers, **settings)
        return
    out.mkdir(parents=True, exist_ok=True)
    if (out/'validation_manifest.json').exists():
        raise ValueError('Use a fresh output directory to avoid mixing end-to-end runs')
    check_reuse(prior, chip)
    dump(out/'validation_manifest.json', dict(reference=str(reference), settings=settings,
                                             workers=args.workers, workload=prior['workload']))
    for relative in ('frontend/near_mem/experiments/transformer.py', 'frontend/near_mem/model/schedule_proxy.py'):
        path = out/'code'/relative; path.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(ROOT/relative, path)
    with (out/'search.log').open('w') as log:
        proc = subprocess.Popen([sys.executable, __file__, '--point', args.point, '--output', str(out),
                                 '--workers', str(args.workers), '--child'], stdout=log, stderr=subprocess.STDOUT)
        dump(out/'process.json', dict(pid=proc.pid, started=time.time()))
        while proc.poll() is None:
            time.sleep(10); cleanup(out)
    cleanup(out)
    if proc.returncode:
        raise SystemExit(proc.returncode)
    current = json.loads((out/'summary.json').read_text())
    measured = json.loads((out/'search.json').read_text())
    measurements = json.loads((out/'measurements.json').read_text())
    comparison = dict(old_cycles=prior['cycles'], new_cycles=current['cycles'],
                      change_percent=100*(current['cycles']/prior['cycles']-1),
                      new_wall_seconds=current['seconds'], workers=args.workers,
                      historical_wall_seconds_not_comparable=prior['seconds'],
                      old_measured=search['measured'], new_measured=measured['measured'],
                      whole_graph_measurements=len({row['key'] for row in measurements}),
                      whole_graph_report_rows=len(measurements))
    dump(out/'comparison.json', comparison)
    print(json.dumps(comparison, indent=2), flush=True)


if __name__ == '__main__':
    main()
