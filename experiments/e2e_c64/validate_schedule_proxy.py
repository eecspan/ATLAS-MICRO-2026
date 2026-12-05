"""Independent old/new operator configurations; reuse prior simulator results."""
import json
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict
from pathlib import Path
import sys
ROOT=Path(__file__).resolve().parents[2];sys.path.insert(0,str(ROOT))
from experiments.e2e_c64.probe_schedule_proxy import job,OUT
from frontend.near_mem.model.transformer import Workload
from frontend.near_mem.gemm.plan import load
from frontend.near_mem.model.attention import AttentionPlan,build_attention
from frontend.near_mem.model.attention_proxy import AttentionProxy
from frontend.near_mem.model.schedule_proxy import ScheduleProxy
import time
BASE=ROOT/'results/near_mem/e2e_three_optimizations_20261112'

def measure(r):
 pt,label,name=r['point'],r['label'],r['name']
 f=BASE/'atlas'/pt/('baseline/layer.json' if label=='old' else 'search_current/'+('prefill' if pt=='p' else 'decode')+'/summary.json')
 s=json.loads(f.read_text());w=Workload(**s['workload']);chip=str(ROOT/'configs/architecture/chip/cloud/stratum/atlas.yaml')
 if name=='attention':
  g=build_attention(w.attention,chip,AttentionPlan(**s['best']['configuration']['attention']),True)
  px=ScheduleProxy(chip);v={}
  for k,opts in [('event_peak',dict(channel_memory=False)),('event_channel',{})]:
   start=time.perf_counter();score=sum(px.tasks(op['raw'],g.tensors,**opts) for op in g.operations);v[k]=dict(score=score,seconds=time.perf_counter()-start)
  return dict(case=f'atlas_{pt}_{label}_{name}',actual=r['cycles'],old_proxy=sum(AttentionProxy(chip).tasks(op['raw']) for op in g.operations),**v)
 e=s['best']['configuration']['kernels'][name]
 case=dict(id=f'atlas_{pt}_{label}_{name}',chip=chip,plan=asdict(load(e['plan'])),problem=asdict(w.problems[name]),gated=e['gated'],rope_width=w.attention.hidden if w.rope and name=='qkv' else 0)
 # Current auto uses defer when feasible. These stored configurations all fit;
 # plans without C rotations treat explicit defer as a no-op.
 assert load(e['plan']).sram_bytes(defer=True)<=4*1024**2
 return job((case,'split_defer',dict(cycles=r['cycles'],phase_proxy=None)))

if __name__=='__main__':
 refs=json.loads((BASE/'diagnosis/standalone.json').read_text())
 with ProcessPoolExecutor(4) as pool:rows=list(pool.map(measure,refs))
 (OUT/'validation.json').write_text(json.dumps(rows,indent=2))
 for r in rows:print(r['case'],r['actual'],round(r['event_peak']['score']),round(r['event_channel']['score']))
