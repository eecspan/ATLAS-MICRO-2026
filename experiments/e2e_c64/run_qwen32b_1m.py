"""Serial Qwen32B prefill/decode comparison on the historical 1MiB mesh."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil
import signal
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[2]
METHODS = ('ours', 'tp', 'dram', 't10', 'flash')
CASES = (('prefill', 1), ('decode', 32))
CHIP = Path('experiments/e2e_c64/configs/chip.yaml')
SIM_TIMEOUT = 12*3600
JOB_TIMEOUT = 24*3600


def write(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix+'.tmp')
    tmp.write_text(json.dumps(value, indent=2)+'\n')
    tmp.replace(path)


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def child():
    # Runtime controls only: search workers and selected candidates stay intact.
    # Forked workers inherit these controls; model/compiler code is unchanged.
    from frontend.near_mem.tasks import Graph
    from frontend.near_mem.experiments.transformer import Experiment
    from frontend.near_mem.experiments.inference import main
    Graph.simulate.__defaults__ = (SIM_TIMEOUT, None)
    measure = Experiment.measure_many
    def bounded(self, configs, label, workers, deadline=None, abort=True):
        return measure(self, configs, label, min(workers, 4), deadline, abort)
    Experiment.measure_many = bounded
    sys.argv = [sys.argv[0], *sys.argv[2:]]
    main()


def prepare(out):
    if (out/'manifest.json').exists():
        raise RuntimeError('Output already initialized; use a new directory')
    code = out/'code'
    code.mkdir(parents=True)
    for name in ('frontend', 'configs'):
        shutil.copytree(ROOT/name, code/name, ignore=shutil.ignore_patterns('__pycache__', '*.pyc'))
    shutil.copytree(ROOT/'experiments/e2e_c64/configs', code/'experiments/e2e_c64/configs')
    for name in ('simulator', 'pyta', '.git'):
        (code/name).symlink_to(ROOT/name, target_is_directory=True)
    shutil.copy2(__file__, out/'driver_snapshot.py')
    configs = [CHIP, Path('experiments/e2e_c64/configs/dram.yaml'),
               Path('experiments/e2e_c64/configs/mesh'), Path('configs/architecture/noc/techfile.txt')]
    assert all(digest(ROOT/p) == digest(code/p) for p in configs)
    write(out/'manifest.json', dict(created=time.time(),
        revision=subprocess.check_output(['git','rev-parse','HEAD'],cwd=ROOT,text=True).strip(),
        methods=METHODS, cases=CASES, chip=str(CHIP), config_sha256={str(p):digest(code/p) for p in configs},
        backend_sha256={str(p):digest(p) for p in (ROOT/'simulator/build/lib').glob('*.so')},
        search_workers=16, simulation_workers=4, keep=8, candidates=32, budget=4, tiles=2, width=64,
        simulator_timeout=SIM_TIMEOUT, job_timeout=JOB_TIMEOUT, search_deadline=None,
        workload=dict(input=4096,generate=4096,chunk=512,layers=64,query_heads=40,kv_heads=8,head_dim=128,ffn=27648),
        representative_points=dict(prefill=dict(batch=1,queries=512,context=2304),
                                   decode=dict(batch=32,queries=1,context=6144))))
    (out/'working_tree.patch').write_bytes(subprocess.check_output(['git','diff'],cwd=ROOT))


def validate(run, phase):
    summary = json.loads((run/phase/'summary.json').read_text())
    search = json.loads((run/phase/'search.json').read_text())
    selected = [g for g in search['graphs'] if g['simulated']]
    results = list((run/phase/'runs').glob('*/result.json'))
    if not selected or len(results) != len(selected):
        raise RuntimeError('Incomplete selected graph measurements')
    checks = []
    for path in results:
        result = json.loads(path.read_text())
        resources = json.loads((path.parent/'graph.json').read_text())['resources']
        for name, counts in [('total',resources['total']), *resources['operators'].items()]:
            actual = result if name == 'total' else result['operators'][name]
            expected = 2*counts['macs']+counts['vector_ops']
            checks.append(dict(graph=path.parent.name,operator=name,expected=expected,
                               actual=actual['flop_count'],ok=expected == actual['flop_count']))
    ok = all(c['ok'] for c in checks)
    write(run/'validation.json',dict(ok=ok,graphs=len(results),checks=checks))
    if not ok:
        raise RuntimeError('Executed work differs from compiled work; inputs retained')
    assert summary['cycles'] == min(json.loads(p.read_text())['e2e_cycles'] for p in results)
    return summary


def clean(run):
    status = json.loads((run/'status.json').read_text())
    validation = json.loads((run/'validation.json').read_text())
    assert status['state'] == 'complete' and status['exit'] == 0 and validation['ok']
    count = size = 0
    for p in run.rglob('core_*.yaml'):
        size += p.stat().st_size
        p.unlink()
        count += 1
    write(run/'cleanup.json',dict(files=count,logical_bytes=size,time=time.time()))


def resources(pid):
    rows = {}
    for line in subprocess.check_output(['ps','-eo','pid=,ppid=,rss='],text=True).splitlines():
        p, parent, rss = map(int,line.split()); rows[p] = (parent,rss)
    family = {pid}
    while True:
        new = {p for p,(parent,_) in rows.items() if parent in family}
        if new <= family:
            break
        family |= new
    available = next(int(line.split()[1]) for line in Path('/proc/meminfo').read_text().splitlines()
                     if line.startswith('MemAvailable:'))
    return dict(time=time.time(),processes=len(family & rows.keys()),
                summed_rss_gib=sum(rows[p][1] for p in family if p in rows)/1024**2,
                available_gib=available/1024**2)


def run_one(out, phase, batch, method):
    run = out/phase/method
    code = out/'code'
    manifest = json.loads((out/'manifest.json').read_text())
    for p,h in manifest['backend_sha256'].items():
        if digest(Path(p)) != h:
            raise RuntimeError('Simulator binary changed: '+p)
    args = [str(ROOT/'.venv/bin/python'),'-u',str(out/'driver_snapshot.py'),'--child',
            '--chip',str(code/CHIP),'--output',str(run),'--method',method,'--phase',phase,'--batch',str(batch),
            '--input','4096','--generate','4096','--chunk','512','--layers','64',
            '--query-heads','40','--kv-heads','8','--head-dim','128','--ffn','27648',
            '--budget','4','--tiles','2','--width','64','--keep','8','--candidates','32','--tile-min','8','--workers','16']
    write(run/'command.json',dict(argv=args,cwd=str(code)))
    started = time.monotonic()
    write(out/'status.json',dict(state='running',phase=phase,method=method,started=time.time()))
    print('START',phase,method,flush=True)
    env = dict(os.environ,PYTHONPATH=f'{code}:{ROOT/"simulator"}',OPENBLAS_NUM_THREADS='1',
               OMP_NUM_THREADS='1',MKL_NUM_THREADS='1')
    reason = None
    with (run/'run.log').open('w') as log:
        proc = subprocess.Popen(args,cwd=code,env=env,stdin=subprocess.DEVNULL,stdout=log,
                                stderr=subprocess.STDOUT,start_new_session=True)
        while proc.poll() is None:
            sample = resources(proc.pid)
            with (run/'telemetry.jsonl').open('a') as f:
                f.write(json.dumps(sample)+'\n')
            write(run/'progress.json',sample)
            if sample['available_gib'] < 128 or time.monotonic()-started > JOB_TIMEOUT:
                reason = 'memory_reserve' if sample['available_gib'] < 128 else 'job_timeout'
                os.killpg(proc.pid,signal.SIGTERM)
                try:
                    proc.wait(timeout=20)
                except subprocess.TimeoutExpired:
                    pass
                # Also reap any descendants surviving their parent.
                try:
                    os.killpg(proc.pid,signal.SIGKILL)
                except ProcessLookupError:
                    pass
                proc.wait()
                break
            try:
                proc.wait(timeout=30)
            except subprocess.TimeoutExpired:
                pass
    elapsed = time.monotonic()-started
    write(run/'status.json',dict(state='validating' if proc.returncode == 0 else 'failed',
                                exit=proc.returncode,seconds=elapsed,reason=reason))
    if proc.returncode:
        raise RuntimeError(f'{phase}/{method} failed: exit={proc.returncode}, reason={reason}')
    summary = validate(run,phase)
    write(run/'status.json',dict(state='complete',exit=0,seconds=elapsed,cycles=summary['cycles']))
    clean(run)
    print('END',phase,method,'cycles',summary['cycles'],'seconds',round(elapsed),flush=True)


def report(out):
    rows=[]
    for phase,batch in CASES:
        for method in METHODS:
            run=out/phase/method
            if not (run/'status.json').exists():
                continue
            state=json.loads((run/'status.json').read_text())
            if state['state'] != 'complete':
                continue
            s=json.loads((run/phase/'summary.json').read_text())
            rows.append(dict(phase=phase,batch=batch,method=method,cycles=s['cycles'],
                             seconds=state['seconds'],clock=s['clock']))
    write(out/'comparison.json',rows)
    keys=('phase','batch','method','cycles','seconds')
    (out/'comparison.tsv').write_text('\t'.join(keys)+'\n'+''.join(
        '\t'.join(str(r[k]) for k in keys)+'\n' for r in rows))


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--output',type=Path,required=True)
    args=parser.parse_args(); out=args.output.resolve()
    prepare(out)
    for phase,batch in CASES:
        for method in METHODS:
            try:
                run_one(out,phase,batch,method)
                report(out)
            except BaseException as error:
                write(out/'status.json',dict(state='failed',phase=phase,method=method,error=repr(error)))
                raise
    write(out/'status.json',dict(state='complete',finished=time.time(),experiments=10))


if __name__ == '__main__':
    if len(sys.argv)>1 and sys.argv[1]=='--child':
        child()
    else:
        main()
