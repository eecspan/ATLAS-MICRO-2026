"""Draw Figure 3 from saved ``data/<tag>/cells.json`` (no simulation).

One panel per method, shared y axis. For every core count a stacked bar of
the busy cycles of the busiest core per resource (compute, DRAM, NoC) and a
line through the end-to-end cycles; bar height above the line is the time
hidden by overlap.
"""
import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

HERE = Path(__file__).resolve().parent
ORDER = ('tp', 'dram', 't10', 'ours')
TITLES = dict(tp='Replication', dram='DRAM passing', t10='T10-style on-chip passing', ours='Janus')
STACK = (('compute', 'Compute', '#4c72b0'), ('dram', 'DRAM', '#dd8452'), ('noc', 'NoC', '#55a868'))


def draw(cells, out, unit=1e3, formats=('pdf', 'png')):
    cores = sorted({c['cores'] for c in cells})
    by = {(c['method'], c['cores']): c for c in cells}
    methods = [m for m in ORDER if any((m, n) in by for n in cores)]
    plt.rcParams.update({'font.family': 'serif', 'font.serif': ['TeX Gyre Termes', 'Nimbus Roman', 'Times New Roman',
                         'DejaVu Serif'], 'font.size': 8, 'axes.linewidth': 0.6, 'pdf.fonttype': 42})
    fig, axes = plt.subplots(1, len(methods), figsize=(7.0, 2.1), sharey=True)
    axes = [axes] if len(methods) == 1 else axes
    x = range(len(cores))
    for ax, method in zip(axes, methods):
        for i, n in enumerate(cores):
            cell = by.get((method, n))
            if cell is None:
                continue
            bottom = 0
            for key, label, color in STACK:
                ax.bar(i, cell[key]/unit, 0.6, bottom=bottom, color=color, edgecolor='white', linewidth=0.4,
                       label=label if i == 0 else None)
                bottom += cell[key]/unit
        points = [(i, by[method, n]['e2e']/unit) for i, n in enumerate(cores) if (method, n) in by]
        ax.plot(*zip(*points), color='black', marker='o', markersize=3, linewidth=1.0, label='End-to-end')
        ax.set_title(TITLES[method], fontsize=8)
        ax.set_xticks(list(x), [str(n) for n in cores]); ax.set_xlabel('Cores')
        ax.grid(axis='y', linewidth=0.3, alpha=0.6); ax.set_axisbelow(True)
        for side in ('top', 'right'):
            ax.spines[side].set_visible(False)
    axes[0].set_ylabel('Cycles (K)')
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc='upper center', ncol=4, frameon=False, bbox_to_anchor=(0.5, 1.04))
    fig.tight_layout(rect=(0, 0, 1, 0.92))
    for f in formats:
        fig.savefig(out.with_suffix('.'+f), dpi=300, bbox_inches='tight')
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('tag', help='folder under experiments/fig3_motivation/data')
    ap.add_argument('--output', type=Path, help='figure path without suffix (default: data/<tag>/fig3)')
    a = ap.parse_args()
    data = json.loads((HERE/'data'/a.tag/'cells.json').read_text())
    out = a.output or HERE/'data'/a.tag/'fig3'
    draw(data['cells'], out)
    print(out)


if __name__ == '__main__':
    main()
