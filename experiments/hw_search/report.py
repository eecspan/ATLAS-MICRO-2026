"""Simulated results of the hardware search: one row per (chip, point), with
each baseline's cycles over ours, compute utilization and energy."""
import json
from pathlib import Path
import sys

root = Path(sys.argv[1]); rows = {}
for path in sorted(root.glob('sim/*/*/*/run/summary.json')):
    s = json.loads(path.read_text()); chip, point, method = path.parts[-5:-2]
    rows.setdefault((chip, point), {})[method] = s
methods = ('tp', 't10', 'flash', 'dram')
out = ['| chip | point | ours cycles | ' + ' | '.join(f'{m}/ours' for m in methods) +
       ' | ours/tp compute util | ours/tp energy |', '|' + '---|'*(5+len(methods))]
for (chip, point), r in rows.items():
    if 'ours' not in r:
        continue
    o = r['ours']
    cells = [f"{r[m]['cycles']/o['cycles']:.2f}" if m in r else '-' for m in methods]
    util = f"{o['utilization']['compute']:.2f}/{r['tp']['utilization']['compute']:.2f}" if 'tp' in r else '-'
    energy = f"{o['energy_j']['total']/r['tp']['energy_j']['total']:.2f}" if 'tp' in r else '-'
    out.append(f'| {chip} | {point} | {o["cycles"]:,} | ' + ' | '.join(cells) + f' | {util} | {energy} |')
print('\n'.join(out))
