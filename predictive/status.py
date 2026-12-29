"""Print measured progress and validation results for all pilot variants."""
import argparse
import json
from pathlib import Path


def full_report():
    print('run GPU state step rows rows/s peak_GiB ETA_train_min')
    for arm in ('sft','predict','pair','exchange'):
        root = Path('predictive_runs') / ('full_'+arm)
        if not (root/'metrics.jsonl').exists():
            print(root.name, 'waiting')
            continue
        cfg = json.loads((root/'config.json').read_text())
        rows = [json.loads(line) for line in (root/'metrics.jsonl').read_text().splitlines(True)
                if line.endswith('\n')]
        start = max(i for i,e in enumerate(rows) if e['event']=='start')
        tr = [e for e in rows[start:] if e['event']=='train']
        proc = Path('/proc')/str(cfg['pid'])/'cmdline'
        state = 'running' if proc.exists() and 'predictive.full_train' in proc.read_text() else 'stopped'
        if rows[-1]['event']=='done':
            state = 'trained'
        out = Path('predictive_runs/full_eval')/(root.name+'.json')
        if out.exists():
            state = 'evaluated'
        if not tr:
            print(root.name, state, rows[-1]['step'])
            continue
        last = tr[-1]
        speed = sum(e['rows'] for e in tr)/last['elapsed']
        eta = last['elapsed']/len(tr)*(cfg['steps']-last['step'])/60
        print(root.name,cfg['visible'],state,f"{last['step']}/{cfg['steps']}",last['seen'],
              round(speed,2),last['peak_gib'],round(eta,1))


def report(prefix):
    if prefix == 'full':
        return full_report()
    print('run gpu pid status steps peak_GiB val_step QA_acc grid_AUROC pair_acc removed_acc changed')
    variants = ('direct', 'no_reg', 'hard', 'real_pair') if prefix == 'p1' else 'CDEF'
    if prefix == 'p2':
        variants = ('no_pair','mixed','exchange')
    for variant in variants:
        run = Path('predictive_runs') / f'{prefix}_{variant}'
        if not (run/'metrics.jsonl').exists():
            print(run.name, 'no metrics')
            continue
        cfg = json.loads((run/'config.json').read_text())
        events = [json.loads(line) for line in (run/'metrics.jsonl').read_text().splitlines(True)
                  if line.endswith('\n')]
        train = [e for e in events if e['event']=='train']
        val = next((e for e in reversed(events) if e['event']=='val'), {})
        proc = Path('/proc')/str(cfg['pid'])/'cmdline'
        state = 'running' if proc.exists() and run.name in proc.read_text() else 'stopped'
        if events and events[-1]['event']=='done':
            state = 'done'
        scores = [round(val[k], 4) if k in val else '-' for k in
                  ('step','qa_acc','grid_auroc','pair_correct','removed_acc','changed')]
        print(run.name, cfg['visible'], cfg['pid'], state, f"{len(train)}/{cfg['steps']}",
              train[-1]['peak_gib'] if train else '-', *scores)


    if prefix == 'p2':
        folder = Path('predictive_runs/p2_eval')
        print('model calibration_rows test_rows threshold zero_balanced calibrated_balanced auc')
        for name in ['stage1_C','stage1_F','p1_hard','p1_real_pair','stage1_E'] + ['p2_'+v for v in variants]:
            paths = [folder/f'{name}_{part}.jsonl' for part in ('cal','test')]
            counts = [len(p.read_text().splitlines()) if p.exists() else 0 for p in paths]
            result = folder/f'{name}.json'
            if result.exists():
                m = json.loads(result.read_text())['metrics']
                full = m['scores']['full']
                print(name,*counts,m['threshold'],round(full['zero']['balanced'],4),
                      round(full['calibrated']['balanced'],4),round(full['auc'],4))
            else:
                print(name,*counts,'pending')


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('prefix', nargs='?', default='stage1')
    report(p.parse_args().prefix)
