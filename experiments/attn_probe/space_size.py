import sys, time
from collections import Counter
from pathlib import Path
from experiments.hw_search.queue import MODELS
from frontend.near_mem.methods import METHODS
from frontend.near_mem.model.attention import KVLayout, build_attention
from frontend.near_mem.model.transformer import Workload
from frontend.near_mem.tasks import Graph

ROOT = Path('.').resolve()
for chipname, model, batch, queries, context in [('h3_l32','llama8b',64,1,512),('v256_voxel','qwen14b',64,1,1024),
                                                 ('h3_l32','llama8b',4,512,512),('h3_l32','llama8b',1,512,512)]:
    chip = str(ROOT/'experiments/hw_search/configs'/chipname/'chip.yaml')
    m = MODELS[model]
    w = Workload(batch, queries, context, m['query_heads'], m['kv_heads'], m['head_dim'], m['ffn'])
    graph = Graph(chip); p = w.attention; layout = KVLayout(p, graph.cores)
    print(chipname, model, batch, queries, context, 'G', layout.group_cores, 'sram', graph.sram, flush=True)
    for method in ('tp','ours','t10','flash','dram'):
        t0 = time.time(); ps = METHODS[method].attention(layout, graph.sram); dt = time.time()-t0
        c = Counter((pl.requests, pl.loop, pl.batch, pl.context_rotation) for pl in ps)
        print(f'  {method:5s} plans {len(ps):4d} gen {dt:5.1f}s', dict(sorted(c.items())), flush=True)
    ps = METHODS['ours'].attention(layout, graph.sram)
    for pl in sorted(ps, key=lambda x: -x.requests)[:1] + [x for x in ps if x.loop == 'kv'][:1] + \
            sorted((x for x in ps if x.context_rotation > 1), key=lambda x: -x.context_rotation)[:1]:
        t0 = time.time(); build_attention(p, chip, pl); print('  build', round(time.time()-t0,1), 's', pl, flush=True)
