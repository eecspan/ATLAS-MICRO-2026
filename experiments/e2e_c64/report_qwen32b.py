"""Summarize validated runs only; never use the corrupted historical batches."""
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT/'results/near_mem/e2e_qwen32b_mesh64_safe_cleanup_20261117'
METHODS = ('ours', 'tp', 'dram', 't10', 'flash')


def main():
    samples = [json.loads(line) for line in (OUT/'telemetry.jsonl').read_text().splitlines()]
    cleanup = [json.loads(line) for line in (OUT/'cleanup.jsonl').read_text().splitlines()]
    rows = []
    for method in METHODS:
        run = OUT/method
        if not (run/'validation.json').exists():
            continue
        validation = json.loads((run/'validation.json').read_text())
        status = json.loads((run/'status.json').read_text())
        if not validation['ok'] or status['exit'] != 0:
            continue
        summary = json.loads((run/'prefill/summary.json').read_text())
        inference = json.loads((run/'summary.json').read_text())
        search = json.loads((run/'prefill/search.json').read_text())
        clock = summary['clock']
        telemetry = [s for s in samples if s['state'].get('method') == method]
        rows.append(dict(method=method, cycles=summary['cycles'], total_cycles=inference['cycles'],
                         seconds=status['seconds'], phase_seconds=summary['seconds'],
                         search_seconds=sum(clock[k] for k in ('attention', 'scan', 'nominate'))+
                                        sum(clock['propose'].values()),
                         simulation_seconds=clock['simulate'], clock=clock,
                         graphs=len(search['graphs']), simulated=sum(g['simulated'] for g in search['graphs']),
                         checks=len(validation['checks']), hit_deadline=summary['hit_deadline'],
                         memory_throttled=(OUT/(method+'_memory_throttle.jsonl')).exists(),
                         sampled_rss_gib=max((s['rss_gib'] for s in telemetry), default=0),
                         task_bytes_removed=sum(c['bytes'] for c in cleanup if c['run'] == str(run)),
                         remaining_task_files=len(list(run.rglob('core_*.yaml')))))
    tp = next((r['cycles'] for r in rows if r['method'] == 'tp'), None)
    for row in rows:
        row['speedup_vs_tp'] = tp/row['cycles'] if tp else None
    (OUT/'validated_report.json').write_text(json.dumps(rows, indent=2)+'\n')
    lines = ['# Qwen32B prefill on current mesh64', '',
             'All reported results passed per-operator and total FLOP validation.',
             'Hardware: 64 cores, 256 KiB SRAM/core, 64-byte flits; 16 workers, keep=8, serial methods.',
             'Workload: prompt 4096, chunk 512, 40 query heads, 8 KV heads, head dimension 128, FFN 27648.',
             'The representative layer has 512 queries and context 2304. Total cycles scale it by 8 chunks × 64 layers.', '',
             '| Method | Layer cycles | Speedup vs TP | Wall seconds | Search seconds | Simulation seconds | Simulated graphs |',
             '|---|---:|---:|---:|---:|---:|---:|']
    for r in rows:
        speed = f'{r["speedup_vs_tp"]:.3f}x' if tp else 'pending'
        lines.append(f'| {r["method"]} | {r["cycles"]:,} | {speed} | {r["seconds"]:.0f} | '
                     f'{r["search_seconds"]:.0f} | {r["simulation_seconds"]:.0f} | {r["simulated"]} |')
    lines += ['', 'Resource and cleanup observations (RSS is the sampled sum, not unique physical memory):', '',
              '| Method | Peak sampled RSS GiB | Task GiB deleted after validation | Task files remaining |',
              '|---|---:|---:|---:|']
    for r in rows:
        lines.append(f'| {r["method"]} | {r["sampled_rss_gib"]:.1f} | {r["task_bytes_removed"]/1024**3:.2f} | {r["remaining_task_files"]} |')
    lines += ['', 'Historical 20261110 TP used 1024 KiB SRAM/core and 128-byte flits. Its 2,554,128 cycles and 4134 seconds '
              'are not a matched-hardware performance baseline. See COMPARISON_NOTES.md.',
              'The three corrupted 20261116 Qwen32B runs are excluded. This batch retained inputs during simulation.',
              'Stage clocks and validation counts are in validated_report.json. Results, graph metadata, logs and the code snapshot are retained.', '']
    if (OUT/'t10_memory_throttle.jsonl').exists():
        lines += ['T10 initially simulated 8 candidates concurrently. When available system memory dropped to about 200 GiB, '
                  'six simulator processes were paused and the remaining candidates finished two at a time. All eight candidates '
                  'were retained; T10 wall time includes these pauses and is not an equal-concurrency runtime comparison. '
                  'Signals and timestamps are recorded in t10_memory_throttle.jsonl.', '']
    if (OUT/'flash_memory_throttle.jsonl').exists():
        lines += ['Flash initially used two active simulations after its generated task files reached about 108 GiB, '
                  'then increased to four and back to eight as measured system memory remained ample, and later returned to four as memory grew. '
                  'This memory limit preserved all candidates; Flash wall time includes pauses. '
                  'See flash_memory_throttle.jsonl.', '']
    if (OUT/'flash_wait_extension.jsonl').exists():
        lines += ['Flash inner simulator wait deadlines were extended after resource-control pauses: '
                  'only the executor processes waiting for simulator subprocesses were paused until those children exited. '
                  'The outer four-hour method timeout remained active. See flash_wait_extension.jsonl.', '']
    exceeded=[r['method'] for r in rows if r['hit_deadline']]
    if exceeded:
        lines += ['The one-hour search deadline flag is true for '+', '.join(exceeded)+'. '
                  'All eight selected graphs still completed for each method: the protocol lets already-started simulations finish. '
                  'These are complete measurements, not truncated candidate sets.', '']
    lines += [f'Completed methods: {len(rows)}/5. Validated graphs: {sum(r["simulated"] for r in rows)}. '
              f'Per-operator plus total FLOP checks: {sum(r["checks"] for r in rows)}. '
              f'Task YAML removed after validation: {sum(r["task_bytes_removed"] for r in rows)/1024**3:.2f} GiB (logical bytes).', '']
    (OUT/'REPORT.md').write_text('\n'.join(lines))
    print(json.dumps([{k:r[k] for k in ('method','cycles','seconds','speedup_vs_tp','remaining_task_files')}
                      for r in rows], indent=2))


if __name__ == '__main__':
    main()
