"""Isolated schedule ablation; production compiler/search remain unchanged."""
import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import asdict, replace
import hashlib
import json
from math import prod
from pathlib import Path
import subprocess
import sys
import time
import traceback

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
BASE = ROOT / 'results/near_mem/e2e_three_optimizations_20261112'
DEFAULT_OUT = BASE / 'diagnosis/ab_split_controlled'


def dump(path, value):
    tmp = path.with_suffix('.tmp')
    tmp.write_text(json.dumps(value, indent=2))
    tmp.replace(path)


def source_variant(source, mode):
    def edit(old, new):
        nonlocal source
        assert source.count(old) == 1, old
        source = source.replace(old, new)
    if mode == 'joint_wait':
        # Shared A/B must wait for C. Spreading on unrelated layers is unchanged.
        edit("if v!='C' and spread and not together and state_rows:",
             "if v!='C' and spread and not together and state_rows and 'C' not in tensors:")
        edit("row=phase() if v=='C' and not together and len(tensors)>1 else data", 'row=data')
    elif mode.endswith('_nospread'):
        edit('spread=overlap and not p.land and prod(group)>1', 'spread=False')
    return source


def cases():
    from frontend.near_mem.gemm.plan import Plan, Problem, load
    from frontend.near_mem.model.transformer import Workload
    result = []
    for chip in ('atlas', 'mesh64'):
        for point in ('d16', 'd64', 'p'):
            phase = 'prefill' if point == 'p' else 'decode'
            summary = json.loads((BASE / chip / point / 'search_current' / phase / 'summary.json').read_text())
            w = Workload(**summary['workload'])
            for name, entry in summary['best']['configuration']['kernels'].items():
                p = load(entry['plan'])
                if not any('C' in l.tensors and len(l.tensors) > 1 for l in p.layers):
                    continue
                result.append(dict(id=f'{chip}_{point}_{name}', chip=summary['chip'],
                                   problem=asdict(w.problems[name]), plan=asdict(p),
                                   gated=entry['gated'], rope_width=w.attention.hidden if w.rope and name == 'qkv' else 0,
                                   origin='current E2E winner'))
    atlas = str(ROOT / 'configs/architecture/chip/cloud/stratum/atlas.yaml')
    mesh = str(ROOT / 'configs/architecture/chip/near_mem/mesh64/chip.yaml')
    result.append(dict(id='known_mesh64_d16_qkv', chip=mesh, problem=asdict(Problem(16,6144,4096)),
                       plan=asdict(Plan((1,16,4),(2,48,1024),a=(8,1),c=(4,1),layer_order=(0,1))),
                       gated=False, rope_width=0, origin='known raw GEMM regression; no fused epilogue'))
    for kind in ('AC', 'BC'):
        for label, extent in (('operand_heavy', (32,128)), ('balanced', (64,64)), ('c_heavy', (128,32))):
            for grouped in (False, True):
                nonk, k = extent
                tile = (8,nonk,k) if kind == 'AC' else (nonk,8,k)
                p = Plan((1,4,4) if kind == 'AC' else (4,1,4), tile,
                         a=(2,1) if kind == 'AC' else (1,1),
                         b=(1,2) if kind == 'BC' else (1,1),
                         c=(2,1) if kind == 'AC' else (1,2),
                         group=(1,1,2) if grouped else (1,1,1))
                shape = tuple(s*t*r*e for s,t,r,e in zip(p.ps,p.tile,p.periods,(1,1,2)))
                pr = Problem(*shape); p.validate(pr)
                result.append(dict(id=f'synthetic_{kind}_{label}_g{2 if grouped else 1}', chip=atlas,
                                   problem=asdict(pr), plan=asdict(p), gated=False, rope_width=0,
                                   origin='controlled synthetic; same problem/tile across paired group values'))
    return result


def run_job(out, case, mode):
    from frontend.near_mem.gemm import compiler
    from frontend.near_mem.gemm.plan import Problem, load
    from frontend.near_mem.model import kernels
    from frontend.near_mem.model.attention_proxy import AttentionProxy
    from frontend.near_mem.tasks import Graph
    import numpy as np

    out = Path(out); folder = out / 'runs' / case['id'] / mode
    folder.mkdir(parents=True, exist_ok=True)
    started = time.monotonic()
    try:
        source = (out / 'code' / (mode + '.py')).read_text()
        namespace = dict(compiler.__dict__)
        exec(compile(source, str(out / 'code' / (mode + '.py')), 'exec'), namespace)
        kernels.compile_kernel = namespace['compile_kernel']
        p = replace(load(case['plan']), c_accumulate='defer' if 'defer' in mode else 'wait')
        pr = Problem(**case['problem']); p.validate(pr)
        g = Graph(case['chip'])
        if p.sram_bytes(defer='defer' in mode) > g.sram:
            return dict(case=case['id'], mode=mode, status='infeasible_sram')
        # Replay a geometrically equivalent small GEMM, preserving tile counts,
        # layout, grouping and scheduling mode without enormous numeric arrays.
        small_p = replace(p, tile=(2,2,2))
        small_pr = Problem(*(n//t*2 for n,t in zip(pr.shape,p.tile)))
        small_p.validate(small_pr)
        program = namespace['compile_plan'](small_pr, small_p, g.sram, g.capacity)
        rng = np.random.default_rng(317)
        a = rng.normal(size=(small_pr.m,small_pr.k)); b = rng.normal(size=(small_pr.k,small_pr.n))
        np.testing.assert_allclose(program.replay(a,b), a@b, atol=1e-9, rtol=1e-9)
        start = time.monotonic()
        k = kernels.Gemm(pr, p, gated=case['gated']).prepare(g, 'gemm')
        regions, tensors = k.input_layout(g.cores)
        for core,t in enumerate(tensors):
            g.tensor(core, 'x', t['shape'], t['strides'])
        k.compile(g, [replace(r,name='x') for r in regions], rope_width=case['rope_width'])
        compile_s = time.monotonic()-start
        proxy = AttentionProxy(case['chip']); start = time.monotonic()
        score = sum(proxy.tasks(op['raw']) for op in g.operations)
        proxy_s = time.monotonic()-start
        schedule_hash = hashlib.sha256(json.dumps([op['raw'] for op in g.operations],sort_keys=True).encode()).hexdigest()
        result = g.simulate(folder)
        row = dict(case=case['id'],mode=mode,status='ok',cycles=result['result']['e2e_cycles'],
                   phase_proxy=score,compile_s=compile_s,proxy_s=proxy_s,
                   seconds=time.monotonic()-started,replay='passed',schedule_sha256=schedule_hash,
                   raw_steps=[len(op['raw'][0]) for op in g.operations],sram_bytes=k.program.sram_bytes,
                   resources=result['graph']['resources']['total'],critical=result['result'].get('critical'))
        dump(folder/'measurement.json',row)
        for task in folder.glob('*/core_*.yaml'):
            task.unlink()
        return row
    except Exception:
        return dict(case=case['id'],mode=mode,status='error',traceback=traceback.format_exc())


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out',type=Path,default=DEFAULT_OUT)
    parser.add_argument('--workers',type=int,default=4)
    args=parser.parse_args(); out=args.out.resolve(); out.mkdir(parents=True,exist_ok=True)
    if (out/'manifest.json').exists():
        raise RuntimeError('Use a fresh output directory; do not overwrite a recorded experiment')
    (out/'code').mkdir(exist_ok=True)
    source=(ROOT/'frontend/near_mem/gemm/compiler.py').read_text()
    modes=('joint_wait','split_wait','split_defer','split_wait_nospread','split_defer_nospread')
    for mode in modes:
        (out/'code'/f'{mode}.py').write_text(source_variant(source,mode))
    chosen=cases(); jobs=[(c,m) for c in chosen for m in modes
                          if not (m.endswith('_nospread') and prod(c['plan']['group'])==1)]
    from frontend.near_mem.sim import fingerprint
    dump(out/'manifest.json',dict(cases=chosen,jobs=[(c['id'],m) for c,m in jobs],
                                  workers=args.workers,sha256=fingerprint(chosen[0]['chip']),
                                  source_sha256=hashlib.sha256(source.encode()).hexdigest()))
    rows=[]
    with ProcessPoolExecutor(args.workers) as pool:
        futures=[pool.submit(run_job,str(out),c,m) for c,m in jobs]
        for f in as_completed(futures):
            row=f.result(); rows.append(row); dump(out/'summary.json',rows)
            print(json.dumps({k:v for k,v in row.items() if k not in ('resources','critical')}),flush=True)
    dump(out/'status.json',dict(finished=True,jobs=len(jobs),ok=sum(r['status']=='ok' for r in rows),
                                 errors=sum(r['status']=='error' for r in rows)))


if __name__=='__main__':
    main()
