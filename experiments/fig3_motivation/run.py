"""Figure 3: how the four ways of sharing an input scale with the core count.

One GEMM ``Y = X W`` (X: M x K activations, W: K x N weights) is split along
N over all P cores (``ps = (1, P, 1)``): core i computes ``Y[:, n_i]`` from
its local ``W[:, n_i]``, and every core needs the whole X. The methods differ
only in how X reaches the cores, each a fixed structure of the shared
compiler (no new method, nothing changed in ``frontend.near_mem``):

* ``tp``   X replicated by the charged linear all-gather, then local compute
           (``a=(1,1)``, ``mnk`` loop, shared minimum tile, as method ``tp``);
* ``dram`` X cut into P K-segments, rotated around one ring; every whole
           segment lands in the receiver's DRAM and is read again
           (``a=(1,P)``, ``receive='dram_land'``, as method ``dram``);
* ``t10``  the same ring rotated on chip, over the plan-independent 2-D block
           DRAM layout, remote reads charged (``a=(1,P)``, ``layout='global'``,
           ``mnk`` loop, as method ``t10``);
* ``ours`` the same ring streamed through SRAM/NoC from each core's local
           DRAM (``a=(1,P)``, ``receive='sram_consume'``).

W and Y never move (``b = c = (1,1)``). Within its structure each method
searches tiles, loop orders, groups and layer orders as in the main runs: the
shared proxy shortlists ``budget`` plans (plus the best of every structural
family) and ATLAS simulates all of them; the fastest end-to-end is kept.

Raw runs go to ``results/near_mem/fig3_<tag>/`` (JuiceFS, not the system
disk); the condensed records the figure is drawn from go to
``experiments/fig3_motivation/data/<tag>/``. Unless ``--keep-tasks``, the
bulky simulator task files (``core_*.yaml``) of every run are deleted as soon
as it finishes (they are regenerated from the saved plan if needed); results,
manifests and logs stay, so a run directory is a few hundred KiB.
"""
import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import asdict, replace
from datetime import datetime
from functools import partial
import json
from pathlib import Path
import subprocess
import sys
import time

import numpy as np

from frontend.near_mem.gemm.compiler import compile_plan
from frontend.near_mem.gemm.lower import measure
from frontend.near_mem.gemm.plan import Plan, Problem
from frontend.near_mem.gemm.space import LOOPS, Proxy, candidates, families, family
from frontend.near_mem.methods import target
from frontend.near_mem.search import shortlist
from frontend.near_mem.sim import ROOT, fingerprint

from .hardware import HERE, chip as make_chip

METHODS = {
    'tp': dict(a='none', rotation=False, loops=('mnk',)),  # shared tile minimum, as method tp
    'dram': dict(a='ring', receive='dram_land'),
    't10': dict(a='ring', layout='global', loops=('mnk',)),
    'ours': dict(a='ring'),
}


def space(problem, cores, hw, method, split='k'):
    """The fixed-structure space of ``method``: ``space(skip)`` for ``shortlist``.

    ``split`` is the axis X is cut along over the ring: ``'k'`` (core i holds
    ``X[:, k_i]``, the K segments are passed) or ``'m'`` (core i holds
    ``X[m_i, :]``, the row blocks are passed). Replication starts from the
    same single-copy slabs either way."""
    spec = dict(METHODS[method]); ring = spec.pop('a') == 'ring'
    a = ((cores, 1) if split == 'm' else (1, cores)) if ring else (1, 1)
    tile_min = spec.pop('tile_min', hw['tile_min'])
    def fixed(prefix):
        return prefix.a != a or prefix.b != (1, 1) or prefix.c != (1, 1)
    def generate(skip=None):
        return candidates(problem, cores, hw['sram'], tile_min, 'all', 'elk', hw['dram'], parts=[(1, cores, 1)],
                          skip=lambda q: fixed(q) or bool(skip and skip(q)), **spec)
    return generate, spec.get('loops', LOOPS)


def check(problem, plan, hw):
    """Full-size numeric replay of a selected plan."""
    program = compile_plan(problem, plan, hw['sram'], hw['dram'])
    rng = np.random.default_rng(42)
    a = rng.normal(size=(problem.m, problem.k)); b = rng.normal(size=(problem.k, problem.n))
    np.testing.assert_allclose(program.replay(a, b), a@b, rtol=1e-10, atol=1e-9)


def condense(row, rank, generated, measured, chip, cores, method, problem):
    """What the figure needs from one measured plan, distribution charged."""
    r = row['result']; path = Path(row['path'])
    dist_file = path/'distribution/result.json'
    dist = json.loads(dist_file.read_text()) if dist_file.exists() else {}
    manifest = json.loads((path/'manifest.json').read_text())
    return dict(
        method=method, cores=cores, chip=str(Path(chip).relative_to(ROOT)), problem=asdict(problem),
        e2e=r['e2e_cycles'], kernel=r['kernel_cycles'], distribution=r['distribution_cycles'],
        # Busy cycles of the busiest core per resource (ATLAS's aggregation);
        # the replica preparation of tp adds its own DRAM and NoC busy time.
        compute=r['matrix_cycles'], vector=r['vector_cycles'],
        dram=r['dram_cycles']+dist.get('dram_cycles', 0), noc=r['noc_cycles']+dist.get('noc_cycles', 0),
        kernel_dram=r['dram_cycles'], kernel_noc=r['noc_cycles'],
        distribution_dram=dist.get('dram_cycles', 0), distribution_noc=dist.get('noc_cycles', 0),
        dram_read_bytes=manifest['logical_dram_read_bytes'], dram_write_bytes=manifest['logical_dram_write_bytes'],
        noc_bytes=manifest['noc_bytes'], sram_bytes=manifest['sram_bytes'],
        plan=row['plan'], proxy_rank=rank, generated=generated, measured=measured, path=str(path))


def git_state():
    head = subprocess.check_output(['git', '-C', str(ROOT), 'rev-parse', 'HEAD'], text=True).strip()
    dirty = subprocess.check_output(['git', '-C', str(ROOT), 'status', '--short'], text=True).strip()
    return dict(head=head, dirty=bool(dirty))


def prune(path):
    """Delete the regenerable simulator task files of a run; keep results and manifests."""
    freed = 0
    for f in Path(path).rglob('core_*.yaml'):
        freed += f.stat().st_size; f.unlink()
    return freed


def guard(limit_gb, seconds):
    """Kill this worker's simulator children above ``limit_gb`` resident GiB or
    after ``seconds``: one runaway plan must not exhaust the shared host."""
    import os, signal, threading
    me = os.getpid(); start = time.monotonic(); stop = threading.Event()
    def children():
        out = subprocess.run(['ps', '-o', 'pid=,rss=', '--ppid', str(me)], capture_output=True, text=True).stdout
        return [tuple(map(int, line.split())) for line in out.splitlines() if line.strip()]
    def watch():
        while not stop.wait(5):
            over = time.monotonic()-start > seconds
            for pid, rss in children():
                if over or rss > limit_gb*2**20:
                    try:
                        os.kill(pid, signal.SIGKILL)
                    except ProcessLookupError:
                        pass
    threading.Thread(target=watch, daemon=True).start()
    return stop


def measure_pruned(problem, plan, chip, folder, provenance, keep=False, limit_gb=8, seconds=1800):
    """``measure`` under ``guard`` that drops the run's task files right after the simulation.

    A plan already measured completely in ``folder`` is reused (resume). The
    whole measurement, compilation included, is bounded by ``seconds``; a plan
    over the time or memory limit raises and is reported as a failure."""
    import hashlib, signal
    key = hashlib.sha256(json.dumps(asdict(plan), sort_keys=True).encode()).hexdigest()[:24]  # as ``measure``
    done = Path(folder)/key/'result.json'
    if done.exists():
        result = json.loads(done.read_text())
        if 'kernel_cycles' in result:
            return dict(key=key, plan=asdict(plan), result=result, path=str(done.parent))
    def expire(*_):
        raise TimeoutError(f'measurement over {seconds:.0f}s')
    signal.signal(signal.SIGALRM, expire); signal.alarm(int(seconds))
    stop = guard(limit_gb, seconds)
    try:
        row = measure(problem, plan, chip, folder, provenance)
    finally:
        signal.alarm(0)
        stop.set()
        if not keep and (Path(folder)/key).exists():
            prune(Path(folder)/key)  # also the task files of a killed run
    return row


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--shape', type=int, nargs=3, default=(512, 6144, 4096), metavar=('M', 'N', 'K'))
    ap.add_argument('--cores', type=int, nargs='+', default=(4, 16, 64))
    ap.add_argument('--methods', nargs='+', choices=list(METHODS), default=list(METHODS))
    ap.add_argument('--dram', type=int, default=512, help='DRAM GB/s per core at 16 cores (chip total / 16)')
    ap.add_argument('--sram', type=int, default=4096, help='SRAM KiB per core at 16 cores (main chip: 1024)')
    ap.add_argument('--split', choices=('k', 'm'), default='k', help='axis X is cut along over the ring')
    ap.add_argument('--budget', type=int, default=24, help='proxy shortlist per (method, cores), plus family bests')
    ap.add_argument('--workers', type=int, default=32)
    ap.add_argument('--tag', help='output name (default: derived from shape and DRAM)')
    ap.add_argument('--keep-tasks', action='store_true', help='keep task files of every simulated plan')
    ap.add_argument('--limit-gb', type=float, default=8, help='kill a simulation above this resident memory')
    ap.add_argument('--sim-seconds', type=float, default=1800, help='kill a simulation running longer')
    a = ap.parse_args()
    problem = Problem(*a.shape)
    tag = a.tag or (f'm{problem.m}_n{problem.n}_k{problem.k}_dram{a.dram}' + (f'_sram{a.sram}' if a.sram != 4096 else '')
                    + ('_xrow' if a.split == 'm' else ''))
    raw = ROOT/'results/near_mem'/f'fig3_{tag}'; data = HERE/'data'/tag
    raw.mkdir(parents=True, exist_ok=True); data.mkdir(parents=True, exist_ok=True)
    start = time.monotonic()

    jobs = []; cells = {}
    for cores in a.cores:
        chip = make_chip(cores, a.dram, sram_kib=a.sram).resolve(); hw = target(chip); proxy = Proxy(chip)
        provenance = fingerprint(chip)
        for method in a.methods:
            generate, loops = space(problem, cores, hw, method, a.split)
            bound = lambda q, proxy=proxy: proxy.lower(problem, q)+proxy.distribution(problem, q)
            ranked, generated = shortlist(generate, lambda p, proxy=proxy: proxy(problem, p), a.budget, family, bound,
                                          lambda q, loops=loops: families(q, loops))
            if not ranked:
                print(f'{method} c{cores}: no legal plan', flush=True); continue
            folder = raw/f'c{cores}'/method/'runs'
            cells[cores, method] = dict(chip=chip, hw=hw, generated=generated,
                                        ranked=[p for p, _ in ranked], scores=[s for _, s in ranked], rows={})
            for rank, plan in enumerate(cells[cores, method]['ranked']):
                jobs.append(((cores, method, rank), partial(measure_pruned, problem, plan, chip, folder, provenance,
                                                            a.keep_tasks, a.limit_gb, a.sim_seconds)))
            print(f'{method:4} c{cores:<2}: {generated} plans scored, {len(ranked)} to simulate', flush=True)

    failures = []
    with ProcessPoolExecutor(max_workers=a.workers) as pool:
        futures = {pool.submit(job): key for key, job in jobs}
        for done, f in enumerate(as_completed(futures), 1):
            cores, method, rank = futures[f]
            try:
                cells[cores, method]['rows'][rank] = f.result()
            except Exception as error:  # keep the others; report what failed
                failures.append(dict(cores=cores, method=method, rank=rank, error=repr(error)))
            if done % 20 == 0 or done == len(jobs):
                print(f'  {done}/{len(jobs)} simulated ({time.monotonic()-start:.0f}s)', flush=True)

    records = []; measured = []
    for (cores, method), cell in cells.items():
        rows = cell['rows']
        if not rows:
            continue
        for rank, row in sorted(rows.items()):
            measured.append(dict(method=method, cores=cores, proxy_rank=rank, proxy_score=cell['scores'][rank],
                                 e2e=row['result']['e2e_cycles'], plan=row['plan']))
        rank, best = min(rows.items(), key=lambda x: x[1]['result']['e2e_cycles'])
        plan = cell['ranked'][rank]
        if isinstance(plan, Plan):
            check(problem, plan, cell['hw'])
        records.append(condense(best, rank, cell['generated'], len(rows), cell['chip'], cores, method, problem))

    meta = dict(command=' '.join(sys.argv), date=datetime.now().isoformat(timespec='seconds'),
                shape=list(a.shape), cores=list(a.cores), dram_gbps_per_core_at_16=a.dram, split=a.split,
                budget=a.budget,
                seconds=time.monotonic()-start, raw=str(raw), git=git_state(), failures=failures)
    (data/'cells.json').write_text(json.dumps(dict(meta=meta, cells=records), indent=1))
    (data/'measured.json').write_text(json.dumps(measured, indent=1))
    for r in sorted(records, key=lambda r: (r['cores'], list(METHODS).index(r['method']))):
        print(f"c{r['cores']:<2} {r['method']:4} e2e={r['e2e']:>9} compute={r['compute']:>9} dram={r['dram']:>9} "
              f"noc={r['noc']:>9} dist={r['distribution']:>8} rank={r['proxy_rank']}/{r['measured']} "
              f"tile={r['plan']['tile']} loop={r['plan']['loop']}")
    if failures:
        print(f'{len(failures)} simulations failed; see cells.json meta.failures')
    print(f'data: {data}')


if __name__ == '__main__':
    main()
