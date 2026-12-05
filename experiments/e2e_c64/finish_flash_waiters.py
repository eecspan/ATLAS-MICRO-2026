"""Let existing Flash children finish within the outer 4h cap after throttling.

Pause only each executor worker waiting in subprocess.run(timeout=7200),
not its simulator child. Resume the waiter once the child exits, so it reaps
the completed simulator before checking its expired inner wait deadline.
The inference parent and its outer timeout remain running throughout.
"""
import json
import os
from pathlib import Path
import signal
import subprocess
import time

OUT = Path(__file__).resolve().parents[2]/'results/near_mem/e2e_qwen32b_mesh64_safe_cleanup_20261117'


def processes():
    found={}
    for line in subprocess.check_output(['ps','-eo','pid=,ppid=,stat=,args='],text=True).splitlines():
        fields=line.split(None,3)
        if len(fields)==4:
            found[int(fields[0])]=(int(fields[1]),fields[2],fields[3].split())
    return found


def record(action, child, parent):
    with (OUT/'flash_wait_extension.jsonl').open('a') as log:
        log.write(json.dumps(dict(time=time.time(),action=action,child=child,parent=parent))+'\n')


def main():
    procs=processes(); waiting={}
    for pid,(parent,state,args) in procs.items():
        if args[1:3] != ['-m','frontend.near_mem.sim'] or '--output' not in args:
            continue
        path=args[args.index('--output')+1]
        if not path.startswith(str(OUT/'flash/prefill/runs')+'/'):
            continue
        parent_args=procs[parent][2]
        if 'frontend.near_mem.experiments.inference' not in parent_args:
            raise RuntimeError('Unexpected simulator parent')
        waiting[pid]=parent
    if not waiting:
        raise RuntimeError('No Flash simulators found')
    try:
        for child,parent in waiting.items():
            os.kill(parent,signal.SIGSTOP); record('pause_waiter',child,parent)
        while waiting:
            procs=processes()
            for child,parent in list(waiting.items()):
                if child not in procs or procs[child][1].startswith('Z'):
                    if parent in procs:
                        os.kill(parent,signal.SIGCONT)
                    record('resume_waiter',child,parent); del waiting[child]
            time.sleep(10)
    finally:
        for child,parent in waiting.items():
            try:
                os.kill(parent,signal.SIGCONT); record('resume_on_exit',child,parent)
            except ProcessLookupError:
                pass


if __name__=='__main__':
    main()
