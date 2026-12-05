"""Proxy-only screening: the full search of ``experiments.transformer.run`` for
one method, stopped before simulation. Writes ``screen.json`` with the
whole-graph proxy score of every proposed graph and the ``keep`` picks.
No production code is changed."""
import argparse
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from dataclasses import asdict
import json
from pathlib import Path
import time

from frontend.near_mem.experiments import transformer as T
from frontend.near_mem.methods import METHODS, target
from frontend.near_mem.model.attention import KVLayout
from frontend.near_mem.model.transformer import Workload, configuration, tune_native
from frontend.near_mem.sim import dump


def screen(workload, chip, out, method, budget=4, workers=16, tile_min=8, width=64, keep=8, tiles=2,
           candidates=32):
    exp = T.Experiment(workload, chip, out); started = time.monotonic()
    joint = METHODS[method].boundary
    hw = dict(target(chip, tile_min), single_b=True); layout = KVLayout(workload.attention, hw['cores'])
    plans = METHODS[method].attention(layout, hw['sram'])
    if not plans:
        raise ValueError('No SRAM-feasible attention plan')
    search = T.Search(exp, hw, method, workers, joint, tiles); report = {}; clock = {}
    names = list(workload.problems); parts = max(1, workers//len(names))
    jobs = [(name, part) for name in names for part in range(parts)]
    executor = ProcessPoolExecutor(max(1, workers))
    try:
        scans = [executor.submit(T._scan_job, workload, chip, method, hw, budget, tiles, parts, job) for job in jobs]
        options = {'attention': search.attention(plans, executor)}
        clock['attention'] = time.monotonic()-started
        found = [f.result() for f in scans]
    finally:
        executor.shutdown()
    clock['scan'] = time.monotonic()-started-clock['attention']

    def nominate(name):
        pieces = [piece for (n, _), piece in zip(jobs, found) if n == name]
        nomination = {}; pool = [] if joint else None
        proposals, scanned = T.propose_gemm(workload, chip, method, hw, budget, tiles, name, pieces,
                                            workers=search.executor, report=nomination, pool=pool)
        return name, search.gemm(name, proposals, pool), dict(scanned=scanned)
    with ProcessPoolExecutor(max(1, workers)) as shared, ThreadPoolExecutor(len(names)) as threads:
        search.executor = shared
        for name, chosen, record in threads.map(nominate, names):
            options[name] = chosen; report[name] = dict(record, options=len(chosen))
    search.executor = None
    clock['nominate'] = time.monotonic()-started-clock['scan']-clock['attention']
    configs = search.propose(options, width, candidates, keep)
    clock['propose'] = search.report['seconds']
    graphs = search.report['graphs']
    best = min(graphs, key=lambda g: g['whole'])
    result = dict(method=method, workload=asdict(workload), chip=str(Path(chip).resolve()), hw={k: v for k, v in hw.items()},
                  best_whole=best['whole'], best_configuration=best['configuration'],
                  picks=[g for g in graphs if g['simulated']], graphs=len(graphs), gemm=report,
                  options=search.report['options'], clock=clock, seconds=time.monotonic()-started)
    dump(Path(out)/'screen.json', result)
    print(json.dumps(dict(method=method, best_whole=best['whole'], seconds=round(result['seconds'])) ), flush=True)
    return result


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--chip', required=True, type=Path); ap.add_argument('--output', required=True, type=Path)
    ap.add_argument('--method', choices=list(METHODS), required=True)
    for name, value in [('batch', 1), ('queries', 1), ('context', 1024), ('query-heads', 32), ('kv-heads', 8),
                        ('head-dim', 128), ('ffn', 14336), ('workers', 16)]:
        ap.add_argument('--'+name, type=int, default=value)
    a = ap.parse_args()
    w = Workload(a.batch, a.queries, a.context, a.query_heads, a.kv_heads, a.head_dim, a.ffn)
    screen(w, a.chip, a.output, a.method, workers=a.workers)


if __name__ == '__main__':
    main()
