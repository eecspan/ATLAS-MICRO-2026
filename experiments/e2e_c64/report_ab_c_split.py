"""Summarize the controlled split ablation without conflating its factors."""
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2]
DEFAULT = ROOT / 'results/near_mem/e2e_three_optimizations_20261112/diagnosis/ab_split_controlled'


def report(out):
    manifest = json.loads((out / 'manifest.json').read_text())
    rows = json.loads((out / 'summary.json').read_text())
    groups = {}
    for row in rows:
        groups.setdefault(row['case'], {})[row['mode']] = row
    comparisons = []
    table = ['case\tjoint_wait\tsplit_wait\tsplit_defer\tsplit_wait_nospread\tsplit_defer_nospread']
    for case in manifest['cases']:
        modes = groups.get(case['id'], {})
        names = ('joint_wait', 'split_wait', 'split_defer', 'split_wait_nospread', 'split_defer_nospread')
        table.append('\t'.join([case['id'], *[str(modes.get(m, {}).get('cycles', '-')) for m in names]]))
        pairs = [('joint_wait', 'split_wait', 'split_and_spread_vs_joint'),
                 ('split_wait', 'split_defer', 'defer'),
                 ('joint_wait', 'split_defer', 'combined')]
        if 'split_wait_nospread' in modes:
            pairs += [('joint_wait', 'split_wait_nospread', 'split_without_spread'),
                      ('split_wait_nospread', 'split_wait', 'spread_wait'),
                      ('split_defer_nospread', 'split_defer', 'spread_defer')]
        for a, b, effect in pairs:
            left, right = modes.get(a, {}), modes.get(b, {})
            if left.get('status') != 'ok' or right.get('status') != 'ok':
                continue
            delta = right['cycles'] - left['cycles']
            predicted = right['phase_proxy'] - left['phase_proxy']
            comparisons.append(dict(case=case['id'], effect=effect, baseline=a, candidate=b,
                                    cycles_delta=delta, percent=100*delta/left['cycles'],
                                    proxy_delta=predicted,
                                    correct_direction=(delta > 0)-(delta < 0) == (predicted > 0)-(predicted < 0),
                                    identical_schedule=left['schedule_sha256'] == right['schedule_sha256']))
    (out / 'comparison.tsv').write_text('\n'.join(table)+'\n')
    (out / 'comparisons.json').write_text(json.dumps(comparisons, indent=2))
    print('\n'.join(table))
    for effect in sorted({c['effect'] for c in comparisons}):
        selected = [c for c in comparisons if c['effect'] == effect]
        print(effect, dict(faster=sum(c['cycles_delta'] < 0 for c in selected),
                           tied=sum(c['cycles_delta'] == 0 for c in selected),
                           slower=sum(c['cycles_delta'] > 0 for c in selected),
                           proxy_correct=sum(c['correct_direction'] for c in selected),
                           count=len(selected)))


if __name__ == '__main__':
    report(Path(sys.argv[1]) if len(sys.argv) > 1 else DEFAULT)
