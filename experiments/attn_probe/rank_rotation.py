"""Does segment rotation (context_rotation > 1) help prefill attention?

python -m experiments.attn_probe.rank_rotation CHIP MODEL BATCH QUERIES CONTEXT OUT [WORKERS] [TOP]

Schedule-proxy-scores every ours plan (Q placed, as in layer search), then
simulates the TOP best of each class (c == 1, c > 1) and writes rotation.json.
"""
import json
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict
from functools import partial
from pathlib import Path

from experiments.hw_search.queue import MODELS
from frontend.near_mem.experiments.attention import measure
from frontend.near_mem.experiments.transformer import _attention_score
from frontend.near_mem.methods import METHODS
from frontend.near_mem.model.attention import KVLayout
from frontend.near_mem.model.transformer import Workload
from frontend.near_mem.tasks import Graph

ROOT = Path(__file__).resolve().parents[2]


def simulate(problem, chip, out, plan):
    row = measure(problem, chip, out, plan, placed=True)
    for f in Path(out).rglob('core_*.yaml'):
        f.unlink()
    return row['result']['e2e_cycles']


def describe(plan):
    return (f'pq={plan.query_parts} pc={plan.context_parts} c={plan.context_rotation} tile={plan.query_tile} '
            f'kv={plan.kv_tile} shift={plan.query_shift},{plan.kv_shift} req={plan.requests} loop={plan.loop} '
            f'out={plan.output}')


def main():
    chipname, model, batch, queries, context, out = sys.argv[1:7]
    workers = int(sys.argv[7]) if len(sys.argv) > 7 else 16
    top = int(sys.argv[8]) if len(sys.argv) > 8 else 6
    chip = str(ROOT/'experiments/hw_search/configs'/chipname/'chip.yaml'); out = Path(out).resolve()
    out.mkdir(parents=True, exist_ok=True)
    m = MODELS[model]
    w = Workload(int(batch), int(queries), int(context), m['query_heads'], m['kv_heads'], m['head_dim'], m['ffn'])
    graph = Graph(chip); layout = KVLayout(w.attention, graph.cores)
    space = list(METHODS['ours'].attention(layout, graph.sram))
    rotated = sum(p.context_rotation > 1 for p in space)
    print(f'{chipname} {model} B{batch} q{queries} c{context}: {len(space)} plans, {rotated} rotated', flush=True)
    started = time.time()
    with ProcessPoolExecutor(workers) as pool:
        scores = list(pool.map(partial(_attention_score, w, chip), space, chunksize=1))
    print('proxy seconds', round(time.time()-started), flush=True)
    ranked = sorted(zip(scores, space), key=lambda x: x[0])
    rank = {id(p): i for i, (_, p) in enumerate(ranked)}; proxy = {id(p): s for s, p in ranked}
    picks = [p for _, p in [x for x in ranked if x[1].context_rotation == 1][:top]] + \
            [p for _, p in [x for x in ranked if x[1].context_rotation > 1][:top]]
    started = time.time()
    with ProcessPoolExecutor(min(workers, len(picks))) as pool:
        cycles = list(pool.map(partial(simulate, w.attention, chip, out/'runs'), picks, chunksize=1))
    print('simulate seconds', round(time.time()-started), flush=True)
    rows = [dict(plan=asdict(p), proxy=proxy[id(p)], rank=rank[id(p)], cycles=c) for p, c in zip(picks, cycles)]
    for label, keep in (('c=1', lambda r: r['plan']['context_rotation'] == 1),
                        ('c>1', lambda r: r['plan']['context_rotation'] > 1)):
        print(label)
        for r, p in sorted(((r, p) for r, p in zip(rows, picks) if keep(r)), key=lambda x: x[0]['cycles']):
            print(f'  sim {r["cycles"]:10.0f} proxy {r["proxy"]:10.0f} rank {r["rank"]:4d}  {describe(p)}', flush=True)
    best = {label: min((r['cycles'] for r in rows if keep(r)), default=None) for label, keep in
            (('c1', lambda r: r['plan']['context_rotation'] == 1), ('rot', lambda r: r['plan']['context_rotation'] > 1))}
    if best['c1'] and best['rot']:
        print(f'best c=1 {best["c1"]:.0f}  best c>1 {best["rot"]:.0f}  ratio {best["c1"]/best["rot"]:.3f}', flush=True)
    (out/'rotation.json').write_text(json.dumps(dict(chip=chipname, model=model, batch=int(batch), queries=int(queries),
                                                     context=int(context), plans=len(space), rotated=rotated,
                                                     best=best, rows=rows), indent=1))


if __name__ == '__main__':
    main()
