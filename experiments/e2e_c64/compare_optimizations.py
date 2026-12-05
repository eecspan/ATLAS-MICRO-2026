"""Background E2E check: frozen current search and paired old-best schedules."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import time


ROOT = Path(__file__).resolve().parents[2]
BASE = ROOT / 'results/near_mem/search_speed_20261107/after2'
CHIPS = {
    'mesh64': 'configs/architecture/chip/near_mem/mesh64/chip.yaml',
    'atlas': 'configs/architecture/chip/cloud/stratum/atlas.yaml',
}
CASES = [(chip, point) for point in ('d16', 'd64', 'p') for chip in CHIPS]
FIXED = '''import json, sys
from pathlib import Path
from frontend.near_mem.model.transformer import Workload
from frontend.near_mem.experiments.transformer import simulate_graph
baseline, chip, output = map(Path, sys.argv[1:])
s = json.loads(baseline.read_text())
result, graph = simulate_graph(Workload(**s['workload']), chip,
                               s['best']['configuration'], output)
print(json.dumps({'e2e_cycles': result['e2e_cycles']}), flush=True)
'''


def write(path, data):
    temporary = path.with_suffix(path.suffix + '.tmp')
    temporary.write_text(json.dumps(data, indent=2) + '\n')
    temporary.replace(path)


def prepare(out):
    manifest = out / 'manifest.json'
    if manifest.exists():
        return
    out.mkdir(parents=True, exist_ok=True)
    revision = subprocess.check_output(['git', 'rev-parse', 'HEAD'], cwd=ROOT, text=True).strip()
    old_compiler = subprocess.check_output(
        ['git', 'show', 'HEAD:frontend/near_mem/gemm/compiler.py'], cwd=ROOT)
    assert b'def exchange(' in old_compiler and b'c_accumulate' not in old_compiler
    for mode in ('current', 'old_schedule'):
        code = out / 'code' / mode
        code.mkdir(parents=True)
        shutil.copytree(ROOT / 'frontend', code / 'frontend',
                        ignore=shutil.ignore_patterns('__pycache__', '*.pyc'))
        shutil.copytree(ROOT / 'configs', code / 'configs')
        for name in ('simulator', '.git', 'pyta'):
            (code / name).symlink_to(ROOT / name, target_is_directory=True)
        (code / 'run_fixed.py').write_text(FIXED)
        if mode == 'old_schedule':
            (code / 'frontend/near_mem/gemm/compiler.py').write_bytes(old_compiler)
    (out / 'working_tree.patch').write_bytes(subprocess.check_output(['git', 'diff'], cwd=ROOT))
    for chip, point in CASES:
        phase = 'prefill' if point == 'p' else 'decode'
        dest = out / chip / point / 'baseline'
        dest.mkdir(parents=True)
        source = BASE / chip / point / 'ours'
        for name, target in [('summary.json', 'inference.json'),
                             (f'{phase}/summary.json', 'layer.json'),
                             (f'{phase}/search.json', 'search.json')]:
            shutil.copy2(source / name, dest / target)
    hashes = {str(p.relative_to(out)): hashlib.sha256(p.read_bytes()).hexdigest()
              for p in (out / 'code').glob('*/frontend/**/*.py')}
    # The simulator is shared, but its hashes are pinned and checked before each job.
    backend = {str(p): hashlib.sha256(p.read_bytes()).hexdigest()
               for p in (ROOT / 'simulator/build/lib').glob('*.so')}
    write(manifest, dict(created=time.strftime('%Y-%m-%dT%H:%M:%S%z'), revision=revision,
                         baseline=str(BASE), cases=CASES, source_sha256=hashes,
                         backend_sha256=backend, workers=16, deadline=3600,
                         note='Historical numbers are references, not a pure ablation. '
                         'Fixed old-best pairs use the same current backend and common code, '
                         'changing only compiler.py. Current search also includes the new proxy.'))


def cleanup(run, finished=False):
    removed = size = 0
    for task in run.rglob('core_*.yaml'):
        # Only successful simulations may be cleaned while the job is running.
        ready = any((parent / 'result.json').exists() for parent in (task.parent, task.parent.parent))
        if not finished and not ready:
            continue
        size += task.stat().st_size
        task.unlink()
        removed += 1
    if removed:
        with (run / 'cleanup.jsonl').open('a') as f:
            f.write(json.dumps(dict(time=time.time(), files=removed, bytes=size)) + '\n')


def report(out):
    rows = []
    for chip, point in CASES:
        case = out / chip / point
        old = json.loads((case / 'baseline/layer.json').read_text())
        row = dict(chip=chip, point=point, historical_cycles=old['cycles'])
        for name in ('fixed_old', 'fixed_current'):
            path = case / name / 'result.json'
            if path.exists():
                row[name] = json.loads(path.read_text())['e2e_cycles']
        phase = 'prefill' if point == 'p' else 'decode'
        path = case / 'search_current' / phase / 'summary.json'
        if path.exists():
            s = json.loads(path.read_text())
            row.update(search_current=s['cycles'], hit_deadline=s['hit_deadline'])
        for name in ('fixed_current', 'search_current'):
            if name in row and 'fixed_old' in row:
                row[name + '_speedup'] = row['fixed_old'] / row[name]
        rows.append(row)
    write(out / 'comparison.json', rows)
    lines = ['chip\tpoint\thistorical\tfixed_old\tfixed_current\tsearch_current\tfixed_speedup\tsearch_speedup\thit_deadline']
    for r in rows:
        keys = ('chip', 'point', 'historical_cycles', 'fixed_old', 'fixed_current', 'search_current',
                'fixed_current_speedup', 'search_current_speedup', 'hit_deadline')
        lines.append('\t'.join(str(r.get(k, '-')) for k in keys))
    (out / 'comparison.tsv').write_text('\n'.join(lines) + '\n')


def run_job(out, chip, point, name):
    run = out / chip / point / name
    run.mkdir(exist_ok=True)
    if (run / 'status.json').exists():
        return
    manifest = json.loads((out / 'manifest.json').read_text())
    for path, digest in manifest['backend_sha256'].items():
        if hashlib.sha256(Path(path).read_bytes()).hexdigest() != digest:
            raise RuntimeError('Simulator binary changed since launch: ' + path)
    mode = 'old_schedule' if name == 'fixed_old' else 'current'
    code = out / 'code' / mode
    chip_path = code / CHIPS[chip]
    python = str(ROOT / '.venv/bin/python')
    if name.startswith('fixed_'):
        args = [python, '-u', '-m', 'run_fixed', str(run.parent / 'baseline/layer.json'),
                str(chip_path), str(run)]
    else:
        args = [python, '-u', '-m', 'frontend.near_mem.experiments.inference',
                '--chip', str(chip_path), '--output', str(run), '--method', 'ours',
                '--phase', 'prefill' if point == 'p' else 'decode',
                '--batch', '1' if point == 'p' else point[1:],
                '--input', '2048', '--generate', '256', '--chunk', '512', '--layers', '1',
                '--query-heads', '32', '--kv-heads', '8', '--head-dim', '128', '--ffn', '14336',
                '--budget', '4', '--tiles', '2', '--attention-budget', '32', '--width', '64',
                '--keep', '8', '--passes', '2', '--refine', '3', '--tile-min', '8',
                '--workers', '16', '--deadline', '3600']
    env = dict(os.environ, PYTHONPATH=f'{code}:{ROOT / "simulator"}',
               OPENBLAS_NUM_THREADS='1', OMP_NUM_THREADS='1', MKL_NUM_THREADS='1')
    started = time.time()
    write(out / 'status.json', dict(state='running', chip=chip, point=point, job=name, started=started))
    write(run / 'command.json', dict(argv=args, cwd=str(code)))
    print(f'START {chip} {point} {name}', flush=True)
    with (run / 'run.log').open('w') as log:
        proc = subprocess.Popen(['timeout', '--signal=TERM', '--kill-after=30s', '7200s', *args],
                                cwd=code, env=env, stdout=log, stderr=subprocess.STDOUT,
                                start_new_session=True)
        while proc.poll() is None:
            time.sleep(30)
            cleanup(run)
    cleanup(run, finished=True)
    write(run / 'status.json', dict(exit=proc.returncode, seconds=time.time()-started))
    report(out)
    print(f'END {chip} {point} {name} exit={proc.returncode}', flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', required=True, type=Path)
    parser.add_argument('--prepare-only', action='store_true')
    a = parser.parse_args()
    out = a.output.resolve()
    prepare(out)
    report(out)
    if a.prepare_only:
        return
    for chip, point in CASES:
        for name in ('fixed_old', 'fixed_current', 'search_current'):
            run_job(out, chip, point, name)
    failures = [str(p.relative_to(out)) for p in out.glob('*/*/*/status.json')
                if json.loads(p.read_text())['exit'] != 0]
    write(out / 'status.json', dict(state='complete' if not failures else 'finished_with_errors',
                                   failures=failures, finished=time.time()))


if __name__ == '__main__':
    main()
