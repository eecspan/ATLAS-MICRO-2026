"""Print speedups over tp for one or more fig4 tags (merged by (method, M)).
Usage: python -m experiments.fig4_coupling.summary qkv_main qkv_var qkv_big
"""
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent


def load(tags):
    cells = {}
    for tag in tags:
        f = HERE/'data'/tag/'cells.json'
        if f.exists():
            for c in json.loads(f.read_text())['cells']:
                cells[c['method'], c['m']] = c
    return cells


def table(cells):
    ms = sorted({m for _, m in cells}); meths = sorted({me for me, _ in cells})
    print('method'.ljust(11), *[str(m).rjust(7) for m in ms])
    for me in meths:
        row = []
        for m in ms:
            c, t = cells.get((me, m)), cells.get(('tp', m))
            if c is None: row.append('-')
            elif 'error' in c: row.append('ERR')
            elif t and 'cycles' in t: row.append(f"{t['cycles']/c['cycles']:.2f}")
            else: row.append(str(c['cycles']))
        print(me.ljust(11), *[r.rjust(7) for r in row])


if __name__ == '__main__':
    table(load(sys.argv[1:]))
