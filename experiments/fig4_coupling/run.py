"""Figure 4b: the best plan shifts from decode to chunked prefill.

One Llama-3-8B projection ``Y = X W`` (``--n``, ``--k`` fixed) over a sweep of
token counts M on the main near-memory chip. Every method is the registered
single-GEMM search of ``frontend.near_mem.experiments.gemm`` (proxy shortlist,
ATLAS measures the shortlist, fastest kept), so nothing in the compiler
changes. Besides the registered methods, ``ours_<loop>`` is our full space with
the intra-core loop order fixed to ``<loop>`` (outer to inner, e.g. ``nmk``):
the ablation that shows whether one fixed intra-core schedule suffices.

Raw runs: ``results/near_mem/fig4_<tag>/<method>_m<M>/``; condensed records:
``experiments/fig4_coupling/data/<tag>/cells.json``.
"""
import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import dataclass, replace
import json
from pathlib import Path
import traceback

from frontend.near_mem.experiments import gemm
from frontend.near_mem.gemm.plan import Problem
from frontend.near_mem.gemm.space import LOOPS
from frontend.near_mem.methods import METHODS, Method
from frontend.near_mem.sim import ROOT

HERE = Path(__file__).resolve().parent
for _loop in LOOPS:
    # ``candidates`` pins the group (where the passing loop s sits in the nest)
    # to (1,1,1) when only one loop order is given; listing the order twice
    # keeps the group search (duplicates are dropped by ``schedule_key``), so
    # only the intra-core loop order is fixed.
    METHODS.setdefault('ours_'+_loop, replace(METHODS['ours'], name='ours_'+_loop, loops=(_loop, _loop)))


@dataclass(frozen=True)
class Restricted(Method):
    """Our space restricted to one structure (``shell``: ps, a, b, c over P
    cores) and/or to plans whose passing loop is innermost (``innermost``:
    group (1,1,1), every passed tile used once per step)."""
    shell: tuple = None
    innermost: bool = False

    def space(self, problem, cores, *args, skip=None, **kw):
        def fixed(q):
            if self.shell is not None:
                ps, a, b, c = self.shell(cores)
                if (tuple(q.ps), tuple(q.a), tuple(q.b), tuple(q.c)) != (ps, a, b, c):
                    return True
            return bool(skip and skip(q))
        plans = Method.space(self, problem, cores, *args, skip=fixed, **kw)
        return (p for p in plans if not self.innermost or tuple(p.group) == (1, 1, 1))


_ours = {f: getattr(METHODS['ours'], f) for f in METHODS['ours'].__dataclass_fields__}
# decode structure: K split over all cores, partial Y passed (reduction ring)
METHODS['ours_dec'] = Restricted(**{**_ours, 'name': 'ours_dec'},
                                 shell=lambda P: ((1, 1, P), (1, 1), (1, 1), (1, P)))
# prefill structure: N split over all cores, X passed (sharing ring)
METHODS['ours_pre'] = Restricted(**{**_ours, 'name': 'ours_pre'},
                                 shell=lambda P: ((1, P, 1), (1, P), (1, 1), (1, 1)))
METHODS['ours_inner'] = Restricted(**{**_ours, 'name': 'ours_inner'}, innermost=True)


def one(method, m, n, k, chip, root, budget, workers, deadline):
    out = root/f'{method}_m{m}'
    if (out/'summary.json').exists():
        return json.loads((out/'summary.json').read_text())
    if out.exists():
        import shutil; shutil.rmtree(out)
    try:
        return gemm.run(Problem(m, n, k), chip, out, method, budget, workers, deadline=deadline)
    except Exception:
        return dict(method=method, problem=dict(m=m, n=n, k=k), error=traceback.format_exc())


def condense(s):
    if 'error' in s:
        return dict(method=s['method'], m=s['problem']['m'], error=s['error'][-2000:])
    b = s['best']
    return dict(method=s['method'], m=s['problem']['m'], n=s['problem']['n'], k=s['problem']['k'],
                cycles=s['cycles'], roofline=s['roofline'], seconds=s['seconds'],
                breakdown=s.get('breakdown'), plan=b.get('plan'))


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--ms', type=int, nargs='+', default=[16, 64, 128, 256, 512])
    ap.add_argument('--n', type=int, default=6144); ap.add_argument('--k', type=int, default=4096)
    ap.add_argument('--methods', nargs='+', default=['tp', 'local', 'flash', 'ours'])
    ap.add_argument('--chip', type=Path, default=ROOT/'configs/architecture/chip/near_mem/main/chip.yaml')
    ap.add_argument('--tag', required=True)
    ap.add_argument('--budget', type=int, default=16)
    ap.add_argument('--workers', type=int, default=8, help='simulations per run')
    ap.add_argument('--jobs', type=int, default=8, help='runs in parallel')
    ap.add_argument('--deadline', type=float, default=3600)
    a = ap.parse_args()
    root = ROOT/'results/near_mem'/f'fig4_{a.tag}'; root.mkdir(parents=True, exist_ok=True)
    data = HERE/'data'/a.tag; data.mkdir(parents=True, exist_ok=True)
    cells_file = data/'cells.json'
    cells = {(c['method'], c['m']): c for c in json.loads(cells_file.read_text())['cells']} if cells_file.exists() else {}
    jobs = [(meth, m) for m in a.ms for meth in a.methods]
    with ProcessPoolExecutor(a.jobs) as pool:
        futs = {pool.submit(one, meth, m, a.n, a.k, a.chip, root, a.budget, a.workers, a.deadline): (meth, m)
                for meth, m in jobs}
        for f in as_completed(futs):
            c = condense(f.result()); cells[futs[f]] = c
            print(futs[f], c.get('cycles', 'ERROR'), flush=True)
            cells_file.write_text(json.dumps(dict(n=a.n, k=a.k, chip=str(a.chip), budget=a.budget,
                                                  cells=sorted(cells.values(), key=lambda c: (c['m'], c['method']))),
                                             indent=1))


if __name__ == '__main__':
    main()
