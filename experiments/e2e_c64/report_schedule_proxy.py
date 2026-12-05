"""Report prediction error and selection regret separately, with stable ties."""
import hashlib
import json
from pathlib import Path
import statistics

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT/'results/near_mem/e2e_three_optimizations_20261112/diagnosis/schedule_proxy'


def value(row, model):
    return row[model] if model == 'old_proxy' else row[model]['score']


def report():
    rows = json.loads((OUT/'scores.json').read_text())
    validation = json.loads((OUT/'validation.json').read_text())
    subsets = {'selected_real': [r for r in rows if not r['case'].startswith(('known','synthetic'))],
               'known_regression': [r for r in rows if r['case'].startswith('known')],
               'small_synthetic': [r for r in rows if r['case'].startswith('synthetic')],
               'old_new_operators': validation}
    result = {'errors': {}, 'selection': {}}
    for name, data in subsets.items():
        result['errors'][name] = {}
        for model in ('old_proxy','event_peak','event_channel'):
            errors = [100*abs(value(r,model)/r['actual']-1) for r in data]
            result['errors'][name][model] = dict(count=len(data),mean_percent=statistics.mean(errors),
                                                max_percent=max(errors))
    groups = {}
    for row in rows:
        groups.setdefault(row['case'],[]).append(row)
    for model in ('old_proxy','event_peak','event_channel'):
        choices = []
        for name,data in sorted(groups.items()):
            ordered = sorted(data,key=lambda r:r['mode'])
            picked = min(ordered,key=lambda r:value(r,model))
            best = min(r['actual'] for r in ordered)
            tied = [r for r in ordered if value(r,model) == value(picked,model)]
            choices.append(dict(case=name,chosen=picked['mode'],ties=[r['mode'] for r in tied],
                                regret_percent=100*(picked['actual']/best-1),
                                tied_best_regret_percent=100*(min(r['actual'] for r in tied)/best-1),
                                tied_worst_regret_percent=100*(max(r['actual'] for r in tied)/best-1)))
        result['selection'][model] = dict(choices=choices,
            exact=sum(c['regret_percent']==0 for c in choices),
            mean_regret_percent=statistics.mean(c['regret_percent'] for c in choices),
            max_regret_percent=max(c['regret_percent'] for c in choices))
    result['sha256'] = {str(p.relative_to(ROOT)):hashlib.sha256(p.read_bytes()).hexdigest()
                        for p in (ROOT/'frontend/near_mem/model/schedule_proxy.py',OUT/'scores.json',OUT/'validation.json')}
    (OUT/'report.json').write_text(json.dumps(result,indent=2))
    print(json.dumps({**result['errors'],'selection':{k:{x:y for x,y in v.items() if x!='choices'}
                                                   for k,v in result['selection'].items()}},indent=2))


if __name__ == '__main__':
    report()
