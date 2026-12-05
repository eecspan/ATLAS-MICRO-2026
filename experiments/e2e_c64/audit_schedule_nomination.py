"""Audit equal-budget GEMM nominations; comparison logic stays outside production.

Measure only the union of old/coarse and new/fine shortlists, not the full pool.
Historical results are reused only with matching hardware/compiler/backend hashes.
This measures shortlist quality relative to that union, not a global optimum.
"""
import argparse
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict, replace
from functools import partial
import hashlib
import json
from pathlib import Path
import sys
import time

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from frontend.near_mem.experiments.transformer import propose_gemm, simulate_operator, token
from frontend.near_mem.gemm.plan import load
from frontend.near_mem.gemm.space import structure
from frontend.near_mem.methods import METHODS, target
from frontend.near_mem.model.transformer import Workload, roles
from frontend.near_mem.search import diverse
from frontend.near_mem.sim import dump, fingerprint

BASE = ROOT/'results/near_mem/e2e_three_optimizations_20261112'


def clean(folder):
    count = size = 0
    for path in folder.rglob('core_*.yaml'):
        size += path.stat().st_size; count += 1; path.unlink()
    return dict(files=count, bytes=size)


def check_reuse(summary, chip):
    current = fingerprint(chip)
    # Search/experiment orchestration changes, but the measured program and
    # backend must be identical. Check every recorded runtime dependency.
    checked = []
    for key, digest in summary['sha256'].items():
        if key.startswith('binary:'):
            assert current[key] == digest, key
            checked.append(key)
        elif '/code/current/' in key:
            relative = key.split('/code/current/', 1)[1]
            if '/experiments/' in relative or relative == 'frontend/near_mem/search.py':
                continue
            path = ROOT/relative
            assert hashlib.sha256(path.read_bytes()).hexdigest() == digest, relative
            checked.append(relative)
    return checked


def measure(workload, chip, hw, out, reference, job):
    name, choice = job
    key = hashlib.sha256(json.dumps([name, choice], sort_keys=True).encode()).hexdigest()[:20]
    own = out/'operators'/key/'result.json'
    prior = reference/'operators'/key/'result.json'
    source = own if own.exists() else prior
    started = time.monotonic()
    if source.exists():
        cycles = json.loads(source.read_text())['e2e_cycles']
        cleaned = dict(files=0, bytes=0)
    else:
        cycles = simulate_operator(workload, chip, hw, out, name, choice)
        source = own
        cleaned = clean(own.parent)
    return dict(name=name, choice=choice, cycles=cycles, source=str(source),
                seconds=time.monotonic()-started, cleaned=cleaned)


def audit(point, names, out, workers):
    mode = 'prefill' if point == 'p' else 'decode'
    reference = BASE/'atlas'/point/'search_current'/mode
    summary = json.loads((reference/'summary.json').read_text())
    settings = json.loads((reference/'search.json').read_text())
    workload = Workload(**summary['workload'])
    chip = ROOT/'configs/architecture/chip/cloud/stratum/atlas.yaml'
    out.mkdir(parents=True, exist_ok=True)
    checked = check_reuse(summary, chip)
    manifest = dict(workload=asdict(workload), chip=str(chip), reference=str(reference),
                    workers=workers, checked_dependencies=checked, sha256=fingerprint(chip))
    if (out/'manifest.json').exists():
        previous = json.loads((out/'manifest.json').read_text())
        for key in ('workload', 'chip', 'reference', 'sha256'):
            if previous[key] != manifest[key]:
                raise ValueError(f'Audit cache {key} changed; use a fresh output directory')
    dump(out/'manifest.json', manifest)
    hw = dict(target(chip), single_b=True)
    budget, tiles = settings['budget'], settings['tiles']
    records = []
    for name in names:
        path = out/f'{name}_nomination.json'
        if path.exists():
            record = json.loads(path.read_text())
        else:
            report = {}
            started = time.monotonic()
            entries, scanned = propose_gemm(workload, chip, 'ours', hw, budget, tiles, name,
                                            workers=workers, report=report)
            pool = [load(r['plan']) for r in report['candidates']]
            coarse = {load(r['plan']): tuple(r['coarse']) for r in report['candidates']}
            old = diverse(lambda skip=None: iter(pool), coarse.__getitem__, budget, structure, tiles)[0]
            ranked = sorted((p for p, _ in old), key=lambda p: coarse[p][0])
            if METHODS['ours'].oriented(hw['cores']):
                ranked = [q for p in ranked for q in (p, replace(p, transpose=True))]
            old_entries = [dict(plan=asdict(p), native=False, **roles(workload, name)) for p in ranked]
            # Confirm expanded-pool coarse selection reproduces the actual prior
            # shortlist, including its deterministic tie break and twin policy.
            assert [e['plan'] for e in json.loads(json.dumps(old_entries))] == settings['gemm'][name]['chosen']
            legacy = json.loads((BASE/'atlas'/point/'baseline/layer.json').read_text())
            anchor = load(legacy['best']['configuration']['kernels'][name]['plan'])
            anchor = replace(anchor, transpose=False, output='sharded')
            record = dict(name=name, scanned=scanned, seconds=time.monotonic()-started,
                          budget=budget, tiles=tiles, old=old_entries, new=entries, nomination=report,
                          historical_winner_in_pool=anchor in pool,
                          historical_family_in_pool=any(structure(p) == structure(anchor) for p in pool))
            dump(path, record)
        records.append(record)
        print(json.dumps(dict(name=name, seconds=record['seconds'], pool=record['nomination']['coarse_pool'],
                              old=len(record['old']), new=len(record['new']),
                              historical_family_in_pool=record['historical_family_in_pool'])), flush=True)
    jobs = list({(r['name'], token(e)): (r['name'], e) for r in records for e in r['old']+r['new']}.values())
    results = []
    job = partial(measure, workload, chip, hw, out, reference)
    with ProcessPoolExecutor(workers) as pool:
        for result in pool.map(job, jobs):
            results.append(result); dump(out/'measurements.json', results)
            print(json.dumps({k: result[k] for k in ('name', 'cycles', 'seconds', 'source')}), flush=True)
    index = {(r['name'], token(r['choice'])): r['cycles'] for r in results}
    rows = []
    for r in records:
        best = {mode: min(index[r['name'], token(e)] for e in r[mode]) for mode in ('old', 'new')}
        rows.append(dict(name=r['name'], **best, change_percent=100*(best['new']/best['old']-1),
                         pool=r['nomination']['coarse_pool'], nomination_seconds=r['seconds'],
                         old_candidates=len(r['old']), new_candidates=len(r['new'])))
    dump(out/'report.json', dict(operators=rows, measured_union=len(jobs),
                               limitation='Best measured within shortlist union, not entire pool or global optimum'))
    print(json.dumps(rows, indent=2), flush=True)


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--point', choices=['d64', 'p'], default='d64')
    p.add_argument('--names', nargs='+', default=['qkv', 'output'])
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--workers', type=int, choices=range(1, 5), default=4)
    args = p.parse_args()
    audit(args.point, args.names, args.output.resolve(), args.workers)
