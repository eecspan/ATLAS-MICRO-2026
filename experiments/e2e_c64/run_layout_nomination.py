"""E2E check of the DRAM-step coarse proxy, compiled layout edges and joint
proxy nomination (2026-11-14), against the same six points as
``compare_optimizations.py`` (results/near_mem/e2e_three_optimizations_20261112).

Only the proxy/nomination side changed; the three compiler capabilities, the
standalone simulation of every proposal, beam/descent settings and all
simulation budgets are unchanged. For each case this records the new search
(``search``) next to the reference search with the same compiler
(``search_current`` there) and the best known configuration of the old
search re-measured with the current compiler (``fixed_current`` there).

Usage (repository root; one job at a time, 16 search workers, nice/ionice):
  .venv/bin/python experiments/e2e_c64/run_layout_nomination.py --output OUT --prepare-only
  setsid nohup nice -n 10 ionice -c3 .venv/bin/python -u experiments/e2e_c64/run_layout_nomination.py \
      --output OUT > OUT/driver.log 2>&1 < /dev/null &
Progress: OUT/status.json, OUT/driver.log, OUT/<chip>/<point>/search/run.log.
Results: OUT/comparison.tsv / comparison.json (updated after every job).
Per-core task YAMLs of finished simulations are deleted every 30 s.
"""
import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import time

ROOT = Path(__file__).resolve().parents[2]
REFERENCE = ROOT/'results/near_mem/e2e_three_optimizations_20261112'
CHIPS = {'mesh64': 'configs/architecture/chip/near_mem/mesh64/chip.yaml',
         'atlas': 'configs/architecture/chip/cloud/stratum/atlas.yaml'}
CASES = [(chip, point) for point in ('d16', 'd64', 'p') for chip in ('atlas', 'mesh64')]
WORKERS = 16


def write(path, data):
    tmp = path.with_suffix(path.suffix+'.tmp'); tmp.write_text(json.dumps(data, indent=2)+'\n'); tmp.replace(path)


def prepare(out):
    if (out/'manifest.json').exists():
        return
    out.mkdir(parents=True, exist_ok=True)
    code = out/'code'; code.mkdir()
    shutil.copytree(ROOT/'frontend', code/'frontend', ignore=shutil.ignore_patterns('__pycache__', '*.pyc'))
    shutil.copytree(ROOT/'configs', code/'configs')
    for name in ('simulator', '.git', 'pyta'):
        (code/name).symlink_to(ROOT/name, target_is_directory=True)
    revision = subprocess.check_output(['git', 'rev-parse', 'HEAD'], cwd=ROOT, text=True).strip()
    (out/'working_tree.patch').write_bytes(subprocess.check_output(['git', 'diff'], cwd=ROOT))
    backend = {str(p): hashlib.sha256(p.read_bytes()).hexdigest() for p in (ROOT/'simulator/build/lib').glob('*.so')}
    write(out/'manifest.json', dict(created=time.strftime('%Y-%m-%dT%H:%M:%S%z'), revision=revision,
                                    reference=str(REFERENCE), cases=CASES, workers=WORKERS, deadline=3600,
                                    backend_sha256=backend))


def cleanup(run, finished=False):
    removed = size = 0
    for task in run.rglob('core_*.yaml'):
        ready = any((parent/'result.json').exists() for parent in (task.parent, task.parent.parent))
        if finished or ready:
            size += task.stat().st_size; task.unlink(); removed += 1
    if removed:
        with (run/'cleanup.jsonl').open('a') as f:
            f.write(json.dumps(dict(time=time.time(), files=removed, bytes=size))+'\n')


def layer(path):
    return json.loads(path.read_text()) if path.exists() else None


def report(out):
    rows = []
    for chip, point in CASES:
        phase = 'prefill' if point == 'p' else 'decode'; ref = REFERENCE/chip/point
        row = dict(chip=chip, point=point)
        s = layer(ref/'search_current'/phase/'summary.json')
        if s:
            row.update(reference_search=s['cycles'], reference_seconds=round(s['seconds']))
        fixed = layer(ref/'fixed_current'/'result.json')
        if fixed:
            row['reference_fixed'] = fixed['e2e_cycles']
        s = layer(out/chip/point/'search'/phase/'summary.json')
        if s:
            row.update(search=s['cycles'], seconds=round(s['seconds']), hit_deadline=s['hit_deadline'])
            search = layer(out/chip/point/'search'/phase/'search.json')
            row['measured'] = search['measured']
            nomination = layer(out/chip/point/'search'/phase/'nomination.json') or {}
            row['joint_added'] = {k: len(v.get('joint_added', [])) for k, v in nomination.items() if k != 'joint'}
            row['joint_seconds'] = round(nomination.get('joint', {}).get('seconds', 0))
            best = min(x for x in (row.get('reference_search'), row.get('reference_fixed')) if x)
            row['vs_best_known'] = s['cycles']/best
        rows.append(row)
    write(out/'comparison.json', rows)
    keys = ('chip', 'point', 'reference_search', 'reference_fixed', 'search', 'vs_best_known', 'reference_seconds',
            'seconds', 'joint_seconds', 'hit_deadline')
    lines = ['\t'.join(keys)]+['\t'.join(str(r.get(k, '-')) for k in keys) for r in rows]
    (out/'comparison.tsv').write_text('\n'.join(lines)+'\n')


def run_job(out, chip, point):
    run = out/chip/point/'search'; run.mkdir(parents=True, exist_ok=True)
    if (run/'status.json').exists():
        return
    manifest = json.loads((out/'manifest.json').read_text())
    for path, digest in manifest['backend_sha256'].items():
        if hashlib.sha256(Path(path).read_bytes()).hexdigest() != digest:
            raise RuntimeError('Simulator binary changed since launch: '+path)
    code = out/'code'
    args = [str(ROOT/'.venv/bin/python'), '-u', '-m', 'frontend.near_mem.experiments.inference',
            '--chip', str(code/CHIPS[chip]), '--output', str(run), '--method', 'ours',
            '--phase', 'prefill' if point == 'p' else 'decode', '--batch', '1' if point == 'p' else point[1:],
            '--input', '2048', '--generate', '256', '--chunk', '512', '--layers', '1',
            '--query-heads', '32', '--kv-heads', '8', '--head-dim', '128', '--ffn', '14336',
            '--budget', '4', '--tiles', '2', '--attention-budget', '32', '--width', '64',
            '--keep', '8', '--passes', '2', '--refine', '3', '--tile-min', '8',
            '--workers', str(WORKERS), '--deadline', '3600']
    env = dict(os.environ, PYTHONPATH=f'{code}:{ROOT/"simulator"}',
               OPENBLAS_NUM_THREADS='1', OMP_NUM_THREADS='1', MKL_NUM_THREADS='1')
    started = time.time()
    write(out/'status.json', dict(state='running', chip=chip, point=point, started=started))
    write(run/'command.json', dict(argv=args, cwd=str(code)))
    print(f'START {chip} {point}', flush=True)
    with (run/'run.log').open('w') as log:
        proc = subprocess.Popen(['timeout', '--signal=TERM', '--kill-after=30s', '7200s', *args], cwd=code, env=env,
                                stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
        while proc.poll() is None:
            time.sleep(30); cleanup(run)
    cleanup(run, finished=True)
    write(run/'status.json', dict(exit=proc.returncode, seconds=time.time()-started))
    report(out)
    print(f'END {chip} {point} exit={proc.returncode}', flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--output', required=True, type=Path)
    parser.add_argument('--prepare-only', action='store_true')
    parser.add_argument('--cases', nargs='*', help='subset like atlas/d64 mesh64/p')
    a = parser.parse_args(); out = a.output.resolve()
    prepare(out); report(out)
    if a.prepare_only:
        return
    for chip, point in CASES:
        if not a.cases or f'{chip}/{point}' in a.cases:
            run_job(out, chip, point)
    failures = [str(p.relative_to(out)) for p in out.glob('*/*/search/status.json')
                if json.loads(p.read_text())['exit'] != 0]
    write(out/'status.json', dict(state='complete' if not failures else 'finished_with_errors',
                                  failures=failures, finished=time.time()))


if __name__ == '__main__':
    main()
