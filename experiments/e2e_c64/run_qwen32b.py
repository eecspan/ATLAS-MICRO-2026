"""Run the exact 64-core Qwen 32B prefill comparison with bounded artifacts."""
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import time


ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT/'results/near_mem/e2e_qwen32b_mesh64_safe_cleanup_20261117'
CHIP = ROOT/'configs/architecture/chip/near_mem/mesh64/chip.yaml'
METHODS = ('ours', 'tp')
WORKERS = 16
KEEP = 8


def write(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2) + '\n')


def cleanup_tasks(run):
    removed = 0
    bytes_removed = 0
    for path in run.rglob('core_*.yaml'):
        try:
            size = path.stat().st_size
            path.unlink()
            removed += 1
            bytes_removed += size
        except FileNotFoundError:
            pass
    if removed:
        with (OUT/'cleanup.jsonl').open('a') as log:
            log.write(json.dumps(dict(time=time.time(), run=str(run), files=removed,
                                      bytes=bytes_removed)) + '\n')


def prune_large_outputs(run):
    """Keep comparison metadata and remove regenerable simulator directories."""
    phase = run/'prefill'
    status = run/'status.json'
    if not status.exists() or json.loads(status.read_text()).get('exit') != 0:
        return
    if not (run/'summary.json').exists() or not (phase/'summary.json').exists():
        return
    # Called only after a successful process exit and validated summaries.
    # Preserve result.json, graph.json and simulator logs for auditing.
    cleanup_tasks(run)


def prepare():
    OUT.mkdir(parents=True, exist_ok=True)
    if (OUT/'manifest.json').exists():
        raise RuntimeError('Use a fresh output directory; existing experiment is preserved')
    code = OUT/'code'
    code.mkdir()
    for name in ('frontend', 'configs'):
        shutil.copytree(ROOT/name, code/name, ignore=shutil.ignore_patterns('__pycache__', '*.pyc'))
    for name in ('simulator', 'pyta', '.git'):
        (code/name).symlink_to(ROOT/name, target_is_directory=True)
    shutil.copy2(Path(__file__), OUT/'driver_snapshot.py')
    revision = subprocess.check_output(['git', 'rev-parse', 'HEAD'], cwd=ROOT, text=True).strip()
    write(OUT/'manifest.json', dict(
        created=time.strftime('%Y-%m-%dT%H:%M:%S%z'), revision=revision,
        chip=str(CHIP), methods=METHODS, workers=WORKERS, jobs=1,
        backend_sha256={str(p): hashlib.sha256(p.read_bytes()).hexdigest()
                        for p in (ROOT/'simulator/build/lib').glob('*.so')},
        workload=dict(batch=1, input=4096, generate=4096, chunk=512, layers=64,
                      query_heads=40, kv_heads=8, head_dim=128, ffn=27648),
        search=dict(budget=4, tiles=2, width=64, keep=KEEP, candidates=32,
                    tile_min=8, deadline=3600),
    ))


def run_method(method):
    run = OUT/method
    phase = run/'prefill'
    if (phase/'summary.json').exists():
        return
    code = OUT/'code'
    manifest = json.loads((OUT/'manifest.json').read_text())
    for path, digest in manifest['backend_sha256'].items():
        if hashlib.sha256(Path(path).read_bytes()).hexdigest() != digest:
            raise RuntimeError('Simulator binary changed: '+path)
    args = [str(ROOT/'.venv/bin/python'), '-u', '-m',
            'frontend.near_mem.experiments.inference', '--chip', str(code/CHIP.relative_to(ROOT)),
            '--output', str(run), '--method', method, '--phase', 'prefill',
            '--batch', '1', '--input', '4096', '--generate', '4096', '--chunk', '512',
            '--layers', '64', '--query-heads', '40', '--kv-heads', '8', '--head-dim', '128',
            '--ffn', '27648', '--budget', '4', '--tiles', '2', '--width', '64',
            '--keep', str(KEEP), '--candidates', '32', '--tile-min', '8',
            '--workers', str(WORKERS), '--deadline', '3600']
    env = dict(os.environ, PYTHONPATH=f'{code}:{ROOT/"simulator"}',
               OPENBLAS_NUM_THREADS='1', OMP_NUM_THREADS='1', MKL_NUM_THREADS='1')
    write(run/'command.json', dict(argv=args, cwd=str(code)))
    started = time.time()
    write(OUT/'status.json', dict(state='running', method=method, started=started))
    run.mkdir(parents=True, exist_ok=True)
    with (run/'run.log').open('w') as log:
        proc = subprocess.Popen(['timeout', '--signal=TERM', '--kill-after=30s', '14400s', *args],
                                cwd=code, env=env, stdout=log, stderr=subprocess.STDOUT,
                                start_new_session=True)
        proc.wait()
    elapsed = time.time()-started
    write(run/'status.json', dict(exit=proc.returncode, seconds=elapsed, workers=WORKERS))
    write(OUT/'status.json', dict(state='method_complete' if proc.returncode == 0 else 'failed', method=method, elapsed=elapsed,
                                 exit=proc.returncode))
    if proc.returncode:
        raise SystemExit(proc.returncode)


def validate_results(run):
    """Check every simulated graph's executed work before publishing or cleanup."""
    results = list((run/'prefill/runs').glob('*/result.json'))
    if not results:
        raise RuntimeError('No simulator results to validate')
    checks = []
    for path in results:
        result = json.loads(path.read_text())
        resources = json.loads((path.parent/'graph.json').read_text())['resources']
        for name, counts in [('total', resources['total']), *resources['operators'].items()]:
            actual = result if name == 'total' else result['operators'][name]
            expected = 2*counts['macs']+counts['vector_ops']
            checks.append(dict(graph=path.parent.name, operator=name, expected_flops=expected,
                               actual_flops=actual['flop_count'], ok=actual['flop_count'] == expected))
    write(run/'validation.json', dict(ok=all(c['ok'] for c in checks), checks=checks))
    if not all(c['ok'] for c in checks):
        raise RuntimeError('Simulator work does not match compiled tasks; inputs preserved')


def report():
    rows = []
    for method in METHODS:
        summary_path = OUT/method/'summary.json'
        if not summary_path.exists():
            continue
        summary = json.loads(summary_path.read_text())
        phase = summary['phases']['prefill']
        status = json.loads((OUT/method/'status.json').read_text())
        rows.append(dict(method=method, layer_cycles=phase['layer_cycles'],
                         total_cycles=phase['cycles'], wall_seconds=round(status['seconds']),
                         steps=phase['steps'], layers=summary['workload']['layers']))
    write(OUT/'comparison.json', rows)
    keys = ('method', 'layer_cycles', 'total_cycles', 'wall_seconds', 'steps', 'layers')
    (OUT/'comparison.tsv').write_text('\t'.join(keys) + '\n' +
                                     '\n'.join('\t'.join(str(row[k]) for k in keys)
                                               for row in rows) + '\n')


def main():
    prepare()
    for method in METHODS:
        run_method(method)
        validate_results(OUT/method)
        report()
        prune_large_outputs(OUT/method)
    write(OUT/'status.json', dict(state='complete', finished=time.time()))
    report()


if __name__ == '__main__':
    try:
        main()
    except BaseException as error:
        write(OUT/'failure.json', dict(error=repr(error), time=time.time()))
        write(OUT/'status.json', dict(state='failed', error=repr(error), time=time.time()))
        raise
