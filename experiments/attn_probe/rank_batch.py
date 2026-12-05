"""Proxy-rank one decode attention operator's plans, batch rotation vs the rest.

python experiments/attn_probe/rank_batch.py CHIP MODEL BATCH CONTEXT [WORKERS]"""
import sys, time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from experiments.hw_search.queue import MODELS
from frontend.near_mem.methods import METHODS
from frontend.near_mem.model.attention import KVLayout
from frontend.near_mem.model.attention_proxy import AttentionProxy
from frontend.near_mem.model.transformer import Workload
from frontend.near_mem.tasks import Graph

ROOT = Path(__file__).resolve().parents[2]


def score(args):
    chip, problem, plan = args
    proxy = AttentionProxy(chip)
    return proxy.score(problem, plan, False), proxy.score(problem, plan, True)


def main():
    chip, model, batch, context = sys.argv[1:5]
    workers = int(sys.argv[5]) if len(sys.argv) > 5 else 16
    chip = str(ROOT/'experiments/hw_search/configs'/chip/'chip.yaml')
    m = MODELS[model]
    w = Workload(int(batch), 1, int(context), m['query_heads'], m['kv_heads'], m['head_dim'], m['ffn'])
    graph = Graph(chip); p = w.attention; layout = KVLayout(p, graph.cores)
    rows = []
    for method in ('tp', 'ours'):
        for plan in METHODS[method].attention(layout, graph.sram):
            rows.append((method, plan))
    start = time.time()
    with ProcessPoolExecutor(workers) as pool:
        scores = list(pool.map(score, [(chip, p, plan) for _, plan in rows], chunksize=1))
    print('plans', len(rows), 'batch', sum(pl.batch for _, pl in rows), 'seconds', round(time.time()-start))
    table = sorted(zip(scores, rows), key=lambda x: x[0][1])
    def best(f):
        return next(((s, m, pl) for s, (m, pl) in table if f(m, pl)), None)
    for label, f in [('tp', lambda m, pl: m == 'tp'), ('ours non-batch', lambda m, pl: m == 'ours' and not pl.batch),
                     ('ours batch', lambda m, pl: pl.batch)]:
        b = best(f)
        if b:
            (unplaced, placed), _, pl = b
            print(f'{label:18s} placed {placed:9.0f} unplaced {unplaced:9.0f}  pq={pl.query_parts} pc={pl.context_parts} '
                  f'tile={pl.query_tile} kv={pl.kv_tile} shift={pl.query_shift},{pl.kv_shift} req={pl.requests} out={pl.output}')
    print('top10 placed:')
    for (unplaced, placed), (m, pl) in table[:10]:
        print(f'  {placed:9.0f} {unplaced:9.0f} {m} pq={pl.query_parts} pc={pl.context_parts} tile={pl.query_tile} '
              f'kv={pl.kv_tile} batch={pl.batch} req={pl.requests} loop={pl.loop} out={pl.output}')


if __name__ == '__main__':
    main()
