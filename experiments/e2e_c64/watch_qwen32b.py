"""Read-only telemetry for the current serial Qwen32B experiment queue."""
import json
from pathlib import Path
import subprocess
import time

OUT = Path(__file__).resolve().parents[2]/'results/near_mem/e2e_qwen32b_mesh64_safe_cleanup_20261117'


def sample():
    state = json.loads((OUT/'status.json').read_text())
    queue = json.loads((OUT/'baseline_queue.json').read_text())
    methods = {}
    for method in ('ours', 'tp', 'dram', 't10', 'flash'):
        phase = OUT/method/'prefill'
        if not phase.exists():
            continue
        results = list((phase/'runs').glob('*/result.json'))
        completed = []
        for result in results:
            try:
                data = json.loads(result.read_text())
                res = json.loads((result.parent/'graph.json').read_text())['resources']['total']
                completed.append(dict(key=result.parent.name, cycles=data['e2e_cycles'],
                                      work_ok=data['flop_count'] == 2*res['macs']+res['vector_ops']))
            except json.JSONDecodeError:
                pass
        log = OUT/method/'run.log'
        lines = log.read_text().splitlines() if log.exists() else []
        methods[method] = dict(completed=completed, log_end=lines[-3:])
    ps = subprocess.check_output(['ps', '-eo', 'pid=,ppid=,pcpu=,rss=,args='], text=True)
    processes = {}
    roots = set()
    for line in ps.splitlines():
        fields = line.split(None, 4)
        if len(fields) != 5:
            continue
        pid, ppid = map(int, fields[:2])
        processes[pid] = (ppid, float(fields[2]), int(fields[3]))
        if str(OUT) in fields[4] and 'watch_qwen32b' not in fields[4]:
            roots.add(pid)
    descendants = roots.copy()
    while True:
        found = {pid for pid, (ppid, _, _) in processes.items() if ppid in descendants}
        if found <= descendants:
            break
        descendants |= found
    return dict(time=time.time(), state=state, queue=queue, methods=methods,
                processes=len(descendants), cpu_percent=sum(processes[p][1] for p in descendants),
                rss_gib=sum(processes[p][2] for p in descendants)/1024**2)


if __name__ == '__main__':
    while True:
        record = sample()
        with (OUT/'telemetry.jsonl').open('a') as log:
            log.write(json.dumps(record)+'\n')
        tmp = OUT/'telemetry.tmp'
        tmp.write_text(json.dumps(record, indent=2)+'\n')
        tmp.replace(OUT/'telemetry.json')
        if record['queue']['state'] in ('complete', 'failed'):
            break
        time.sleep(30)
