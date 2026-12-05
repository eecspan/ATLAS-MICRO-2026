"""Search and simulate one transformer layer, optionally with request-partitioned KV.

python -m experiments.attn_probe.run CHIP MODEL BATCH QUERIES CONTEXT METHOD LAYOUT OUT [WORKERS]
LAYOUT is ``token`` (the compiler's layout) or ``request`` (``batch_kv.patch``)."""
import sys
import time
from pathlib import Path

from experiments.hw_search.queue import MODELS
from frontend.near_mem.experiments import transformer as T
from frontend.near_mem.model.transformer import Workload

ROOT = Path(__file__).resolve().parents[2]


def main():
    chip, model, batch, queries, context, method, layout, out = sys.argv[1:9]
    workers = int(sys.argv[9]) if len(sys.argv) > 9 else 8
    if layout == 'request':
        from experiments.attn_probe.batch_kv import patch
        patch()
    elif layout != 'token':
        raise SystemExit(f'Unknown layout {layout}')
    m = MODELS[model]
    w = Workload(int(batch), int(queries), int(context), m['query_heads'], m['kv_heads'], m['head_dim'], m['ffn'])
    start = time.time()
    T.run(w, ROOT/'experiments/hw_search/configs'/chip/'chip.yaml', Path(out)/'run', method, workers=workers, keep=8)
    for f in (Path(out)/'run').rglob('core_*.yaml'):
        f.unlink()
    print('wall', round(time.time()-start), flush=True)


if __name__ == '__main__':
    main()
