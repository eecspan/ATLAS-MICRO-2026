"""Print proxy speedups of ours over each baseline from a screen root."""
import json
from pathlib import Path
import sys

root = Path(sys.argv[1]); rows = {}
for path in sorted(root.glob('*/*/*/screen.json')):
    s = json.loads(path.read_text())
    rows.setdefault((path.parts[-4], path.parts[-3]), {})[path.parts[-2]] = s['best_whole']
methods = ('tp', 't10', 'flash', 'dram')
print('%-20s %-26s %10s ' % ('chip', 'point', 'ours') + ' '.join('%8s' % m for m in methods))
for (chip, point), r in sorted(rows.items()):
    if 'ours' not in r:
        continue
    print('%-20s %-26s %10d ' % (chip, point, r['ours']) +
          ' '.join('%8s' % (f'{r[m]/r["ours"]:.3f}' if m in r else '-') for m in methods))
