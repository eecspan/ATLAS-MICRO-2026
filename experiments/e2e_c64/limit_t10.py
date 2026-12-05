"""Finish eight existing simulators two at a time without discarding work."""
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import time

OUT = Path(__file__).resolve().parents[2]/'results/near_mem/e2e_qwen32b_mesh64_safe_cleanup_20261117'
METHOD = sys.argv[1] if len(sys.argv) > 1 else 't10'
SLOTS = int(sys.argv[2]) if len(sys.argv) > 2 else 2
if METHOD not in ('t10', 'flash'):
    raise ValueError('Expected t10 or flash')


def workers():
    found = {}
    for line in subprocess.check_output(['ps','-eo','pid=,rss=,args='], text=True).splitlines():
        fields = line.split(None,2)
        if len(fields) != 3:
            continue
        args = fields[2].split()
        if args[1:3] != ['-m','frontend.near_mem.sim'] or '--worker' not in args or '--output' not in args:
            continue
        path = args[args.index('--output')+1]
        if path.startswith(str(OUT/METHOD/'prefill/runs')+'/'):
            found[int(fields[0])] = (int(fields[1]),path)
    return found


def log(action, pid, path):
    with (OUT/(METHOD+'_memory_throttle.jsonl')).open('a') as f:
        f.write(json.dumps(dict(time=time.time(),action=action,pid=pid,path=path))+'\n')


def main():
    initial=workers()
    if len(initial) != 8:
        raise RuntimeError(f'Expected 8 active {METHOD} simulators, found {len(initial)}')
    ordered=sorted(initial, key=lambda p: initial[p][0], reverse=True)
    pending=ordered[SLOTS:]
    paused=set()
    try:
        for pid in ordered[:SLOTS]:
            os.kill(pid,signal.SIGCONT); log('resume',pid,initial[pid][1])
        for pid in pending:
            os.kill(pid,signal.SIGSTOP); paused.add(pid); log('pause',pid,initial[pid][1])
        while True:
            live=workers()
            paused.intersection_update(live)
            if not live:
                break
            active=set(live)-paused
            while len(active)<SLOTS and pending:
                pid=pending.pop(0)
                if pid not in paused:
                    continue
                os.kill(pid,signal.SIGCONT); paused.remove(pid); active.add(pid)
                log('resume',pid,live[pid][1])
            time.sleep(15)
        log('complete',0,'')
    finally:
        for pid in paused & workers().keys():
            os.kill(pid,signal.SIGCONT); log('resume_on_exit',pid,initial[pid][1])


if __name__ == '__main__':
    main()
