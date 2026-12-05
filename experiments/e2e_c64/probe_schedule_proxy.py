"""Rescore stored ablations in memory, without invoking the simulator."""
import json
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import replace
from pathlib import Path
import sys
import time
ROOT=Path(__file__).resolve().parents[2];sys.path.insert(0,str(ROOT))
BASE=ROOT/'results/near_mem/e2e_three_optimizations_20261112/diagnosis/ab_split_controlled'
OUT=BASE.parent/'schedule_proxy'

def job(args):
 case,mode,reference=args
 from frontend.near_mem.gemm import compiler
 from frontend.near_mem.gemm.plan import load,Problem
 from frontend.near_mem.model import kernels
 from frontend.near_mem.model.schedule_proxy import ScheduleProxy
 from frontend.near_mem.model.attention_proxy import AttentionProxy
 from frontend.near_mem.tasks import Graph
 namespace=dict(compiler.__dict__);exec(compile((BASE/'code'/f'{mode}.py').read_text(),str(BASE/'code'/f'{mode}.py'),'exec'),namespace)
 kernels.compile_kernel=namespace['compile_kernel']
 p=replace(load(case['plan']),c_accumulate='defer' if 'defer' in mode else 'wait')
 g=Graph(case['chip']);k=kernels.Gemm(Problem(**case['problem']),p,gated=case['gated']).prepare(g,'gemm')
 regions,tensors=k.input_layout(g.cores)
 for core,t in enumerate(tensors):g.tensor(core,'x',t['shape'],t['strides'])
 k.compile(g,[replace(r,name='x') for r in regions],rope_width=case['rope_width'])
 px=ScheduleProxy(case['chip']);values={}
 for label,opts in [('event_peak',dict(channel_memory=False)),('event_channel',{}),('event_noc_free',dict(channel_memory=False,network=False))]:
  start=time.perf_counter();s=sum(px.tasks(op['raw'],g.tensors,**opts) for op in g.operations);values[label]=dict(score=s,seconds=time.perf_counter()-start)
 old=reference['phase_proxy']
 if old is None:old=sum(AttentionProxy(case['chip']).tasks(op['raw']) for op in g.operations)
 return dict(case=case['id'],mode=mode,actual=reference['cycles'],old_proxy=old,**values)

def main():
 OUT.mkdir(exist_ok=True);manifest=json.loads((BASE/'manifest.json').read_text());cases={c['id']:c for c in manifest['cases']}
 jobs=[(cases[r['case']],r['mode'],r) for r in json.loads((BASE/'summary.json').read_text())]
 rows=[]
 with ProcessPoolExecutor(4) as pool:
  for f in as_completed([pool.submit(job,j) for j in jobs]):
   r=f.result();rows.append(r);print(json.dumps(r),flush=True);(OUT/'scores.json').write_text(json.dumps(rows,indent=2))
if __name__=='__main__':main()
