"""Run proxy screens from a JSON list of points with bounded concurrency.

A point is ``dict(chip=..., model=..., batch=..., context=..., queries=1, method=...)``;
its output folder is ``<root>/<chip>/<model>_q<queries>_b<batch>_c<context>/<method>``.
Finished points (``screen.json`` present) are skipped. Writes ``table.json``."""
import json
import os
from pathlib import Path
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[2]
MODELS = {
    'llama3b': dict(query_heads=24, kv_heads=8, head_dim=128, ffn=8192),
    'llama8b': dict(query_heads=32, kv_heads=8, head_dim=128, ffn=14336),
    'qwen7b': dict(query_heads=28, kv_heads=4, head_dim=128, ffn=18944),
    'qwen14b': dict(query_heads=40, kv_heads=8, head_dim=128, ffn=13824),
    'qwen32b': dict(query_heads=40, kv_heads=8, head_dim=128, ffn=27648),
    'llama70b': dict(query_heads=64, kv_heads=8, head_dim=128, ffn=28672),
}


def folder(root, p):
    return root/p['chip']/f"{p['model']}_q{p.get('queries', 1)}_b{p['batch']}_c{p['context']}"/p['method']


def command(root, p, workers):
    m = MODELS[p['model']]
    args = [str(ROOT/'.venv/bin/python'), '-m', 'experiments.hw_search.screen',
            '--chip', str(ROOT/'experiments/hw_search/configs'/p['chip']/'chip.yaml'),
            '--output', str(folder(root, p)), '--method', p['method'], '--batch', str(p['batch']),
            '--queries', str(p.get('queries', 1)), '--context', str(p['context']), '--workers', str(workers)]
    for k, v in m.items():
        args += ['--'+k.replace('_', '-'), str(v)]
    return ['nice', '-n', '10', 'ionice', '-c3', *args]


def table(root):
    rows = []
    for path in sorted(root.glob('*/*/*/screen.json')):
        s = json.loads(path.read_text())
        rows.append(dict(chip=path.parts[-4], point=path.parts[-3], method=path.parts[-2],
                         whole=s['best_whole'], seconds=round(s['seconds'])))
    (root/'table.json').write_text(json.dumps(rows, indent=1))
    return rows


def main():
    plan = json.loads(Path(sys.argv[1]).read_text()); root = Path(sys.argv[2]).resolve()
    jobs = int(sys.argv[3]) if len(sys.argv) > 3 else 2; workers = int(sys.argv[4]) if len(sys.argv) > 4 else 12
    env = dict(os.environ, PYTHONPATH=f'{ROOT}:{ROOT/"simulator"}', OPENBLAS_NUM_THREADS='1', OMP_NUM_THREADS='1')
    todo = [p for p in plan if not (folder(root, p)/'screen.json').exists()]
    running = []
    while todo or running:
        while todo and len(running) < jobs:
            p = todo.pop(0); out = folder(root, p); out.mkdir(parents=True, exist_ok=True)
            log = open(out/'run.log', 'w')
            running.append((p, subprocess.Popen(command(root, p, workers), cwd=ROOT, env=env, stdout=log,
                                                stderr=subprocess.STDOUT), log, time.time()))
        time.sleep(5)
        for item in list(running):
            p, proc, log, t0 = item
            if proc.poll() is not None:
                log.close(); running.remove(item)
                print(time.strftime('%H:%M:%S'), 'exit', proc.returncode, round(time.time()-t0), folder(root, p), flush=True)
                table(root)
    table(root)


if __name__ == '__main__':
    main()
