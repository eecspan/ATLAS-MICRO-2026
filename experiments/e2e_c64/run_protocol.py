"""E2E check of the unified search protocol (``experiments.transformer.Search``):
proxy scan -> compiled nomination -> beam over compiled scores -> whole-graph
schedule proxy -> ``keep`` structurally different graphs simulated, the same
for every method. No standalone simulation, no coordinate descent.

Six points (atlas/mesh64 x decode b16/b64/prefill chunk 512), workloads as in
``compare_optimizations.py``. References: ours -> best of the two previous
searches with the current compiler and of the old best re-measured
(``e2e_three_optimizations_20261112``, ``e2e_layout_nomination_20261114``);
baselines -> ``search_speed_20261107/after2`` (old flow, older compiler).

Usage (repository root; nice/ionice; ``--jobs 2 --workers 8`` runs two searches
at once within the same 16-process cap: a search's simulation phase uses only
``keep`` processes for its longest stretch):
  .venv/bin/python experiments/e2e_c64/run_protocol.py --output OUT --prepare-only
  setsid nohup nice -n 10 ionice -c3 .venv/bin/python -u experiments/e2e_c64/run_protocol.py \
      --output OUT [--methods ours tp ...] [--cases atlas/d64 ...] > OUT/driver.log 2>&1 < /dev/null &
Results: OUT/comparison.tsv (updated after every job). Finished jobs are skipped on rerun.
"""
import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import threading
import time
from concurrent.futures import ThreadPoolExecutor

ROOT = Path(__file__).resolve().parents[2]
R = ROOT/'results/near_mem'
CHIPS = {'mesh64': 'configs/architecture/chip/near_mem/mesh64/chip.yaml',
         'atlas': 'configs/architecture/chip/cloud/stratum/atlas.yaml'}
CASES = [(chip, point) for point in ('d16', 'd64', 'p') for chip in ('atlas', 'mesh64')]
METHODS = ('ours', 'tp', 't10', 'flash', 'dram')
WORKERS = 16
LOCK = threading.Lock()
RUNNING = {}


def write(path, data):
    tmp = path.with_suffix(path.suffix+'.tmp'); tmp.write_text(json.dumps(data, indent=2)+'\n'); tmp.replace(path)


def read(path):
    return json.loads(path.read_text()) if path.exists() else None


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
    write(out/'manifest.json', dict(created=time.strftime('%Y-%m-%dT%H:%M:%S%z'), revision=revision, cases=CASES,
                                    workers=WORKERS, jobs=1, keep=8, candidates=32, deadline=3600,
                                    backend_sha256=backend))


def reference(chip, point, method):
    phase = 'prefill' if point == 'p' else 'decode'
    if method != 'ours':
        s = read(R/'search_speed_20261107/after2'/chip/point/method/'summary.json')
        return s and list(s['phases'].values())[0]['layer_cycles']
    found = [read(R/'e2e_three_optimizations_20261112'/chip/point/'search_current'/phase/'summary.json'),
             read(R/'e2e_layout_nomination_20261114'/chip/point/'search'/phase/'summary.json'),
             read(R/'e2e_protocol_20261114'/chip/point/'ours'/phase/'summary.json')]
    values = [s['cycles'] for s in found if s]
    fixed = read(R/'e2e_three_optimizations_20261112'/chip/point/'fixed_current'/'result.json')
    if fixed:
        values.append(fixed['e2e_cycles'])
    return min(values) if values else None


def previous_seconds(chip, point, method):
    phase = 'prefill' if point == 'p' else 'decode'
    if method == 'ours':
        s = read(R/'e2e_layout_nomination_20261114'/chip/point/'search'/phase/'summary.json')
        return s and round(s['seconds'])
    s = read(R/'search_speed_20261107/after2'/chip/point/method/phase/'summary.json')
    return s and round(s['seconds'])


def cleanup(run, finished=False):
    removed = size = 0
    for task in run.rglob('core_*.yaml'):
        ready = any((parent/'result.json').exists() for parent in (task.parent, task.parent.parent))
        if finished or ready:
            size += task.stat().st_size; task.unlink(); removed += 1
    if removed:
        with (run/'cleanup.jsonl').open('a') as f:
            f.write(json.dumps(dict(time=time.time(), files=removed, bytes=size))+'\n')


def report(out):
    rows = []
    for chip, point in CASES:
        phase = 'prefill' if point == 'p' else 'decode'
        for method in METHODS:
            s = read(out/chip/point/method/phase/'summary.json')
            if not s:
                continue
            ref = reference(chip, point, method)
            graphs = (read(out/chip/point/method/phase/'search.json') or {}).get('graphs', [])
            rows.append(dict(chip=chip, point=point, method=method, cycles=s['cycles'], reference=ref,
                             ratio=s['cycles']/ref if ref else None, seconds=round(s['seconds']),
                             previous_seconds=previous_seconds(chip, point, method),
                             clock={k: round(v) for k, v in s.get('clock', {}).items() if not isinstance(v, dict)},
                             proposed=len(graphs), simulated=sum(g['simulated'] for g in graphs),
                             hit_deadline=s['hit_deadline']))
    write(out/'comparison.json', rows)
    keys = ('chip', 'point', 'method', 'cycles', 'reference', 'ratio', 'seconds', 'previous_seconds', 'clock',
            'simulated', 'hit_deadline')
    lines = ['\t'.join(keys)]+['\t'.join(str(r.get(k, '-')) for k in keys) for r in rows]
    (out/'comparison.tsv').write_text('\n'.join(lines)+'\n')


def run_job(out, chip, point, method, workers=WORKERS):
    run = out/chip/point/method; run.mkdir(parents=True, exist_ok=True)
    if (run/'status.json').exists():
        return
    manifest = json.loads((out/'manifest.json').read_text())
    for path, digest in manifest['backend_sha256'].items():
        if hashlib.sha256(Path(path).read_bytes()).hexdigest() != digest:
            raise RuntimeError('Simulator binary changed since launch: '+path)
    code = out/'code'
    args = [str(ROOT/'.venv/bin/python'), '-u', '-m', 'frontend.near_mem.experiments.inference',
            '--chip', str(code/CHIPS[chip]), '--output', str(run), '--method', method,
            '--phase', 'prefill' if point == 'p' else 'decode', '--batch', '1' if point == 'p' else point[1:],
            '--input', '2048', '--generate', '256', '--chunk', '512', '--layers', '1',
            '--query-heads', '32', '--kv-heads', '8', '--head-dim', '128', '--ffn', '14336',
            '--budget', '4', '--tiles', '2', '--width', '64',
            '--keep', str(manifest['keep']), '--candidates', str(manifest['candidates']), '--tile-min', '8',
            '--workers', str(workers), '--deadline', str(manifest['deadline'])]
    env = dict(os.environ, PYTHONPATH=f'{code}:{ROOT/"simulator"}',
               OPENBLAS_NUM_THREADS='1', OMP_NUM_THREADS='1', MKL_NUM_THREADS='1')
    started = time.time()
    with LOCK:
        RUNNING[f'{chip}/{point}/{method}'] = started
        write(out/'status.json', dict(state='running', running=RUNNING))
    write(run/'command.json', dict(argv=args, cwd=str(code)))
    print(f'START {chip} {point} {method}', flush=True)
    with (run/'run.log').open('w') as log:
        proc = subprocess.Popen(['timeout', '--signal=TERM', '--kill-after=30s', '7200s', *args], cwd=code, env=env,
                                stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
        while proc.poll() is None:
            time.sleep(30); cleanup(run)
    cleanup(run, finished=True)
    write(run/'status.json', dict(exit=proc.returncode, seconds=time.time()-started, workers=workers))
    with LOCK:
        RUNNING.pop(f'{chip}/{point}/{method}', None)
        write(out/'status.json', dict(state='running', running=RUNNING))
        report(out)
    print(f'END {chip} {point} {method} exit={proc.returncode}', flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--output', required=True, type=Path)
    parser.add_argument('--prepare-only', action='store_true')
    parser.add_argument('--methods', nargs='*', default=list(METHODS), choices=METHODS)
    parser.add_argument('--cases', nargs='*', help='subset like atlas/d64 mesh64/p')
    parser.add_argument('--jobs', type=int, default=1,
                        help='searches run at once; each gets --workers processes (keep jobs*workers within the CPU cap)')
    parser.add_argument('--workers', type=int, default=WORKERS)
    a = parser.parse_args(); out = a.output.resolve()
    prepare(out); report(out)
    if a.prepare_only:
        return
    # Largest jobs first (prefill, 64 cores), so short ones fill in behind them.
    order = {'p': 0, 'd64': 1, 'd16': 2}
    todo = sorted(((chip, point, method) for method in a.methods for chip, point in CASES
                   if not a.cases or f'{chip}/{point}' in a.cases),
                  key=lambda x: (order[x[1]], x[0] != 'mesh64')) if a.jobs > 1 else \
           [(chip, point, method) for method in a.methods for chip, point in CASES
            if not a.cases or f'{chip}/{point}' in a.cases]
    with ThreadPoolExecutor(max(1, a.jobs)) as pool:
        list(pool.map(lambda job: run_job(out, *job, a.workers), todo))
    failures = [str(p.relative_to(out)) for p in out.glob('*/*/*/status.json')
                if json.loads(p.read_text())['exit'] != 0]
    write(out/'status.json', dict(state='complete' if not failures else 'finished_with_errors',
                                  failures=failures, finished=time.time()))


if __name__ == '__main__':
    main()
