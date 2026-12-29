"""Integrity checks and paired analysis by query image."""
import argparse
import ast
import json
from pathlib import Path

import numpy as np
from sklearn.metrics import roc_auc_score

from .p0 import ROOT, questions, donors, orders


def interval(deltas, rows):
    # Paired image bootstrap, preserving all questions from each sampled image.
    _, ix = np.unique([r['image'] for r in rows], return_inverse=True)
    ix = ix.flatten()
    n = np.bincount(ix)
    sums = np.bincount(ix, weights=deltas)
    sample = np.random.default_rng(42).integers(len(n), size=(10000, len(n)))
    values = sums[sample].sum(1)/n[sample].sum(1)
    return np.round(100*np.quantile(values, [.025, .975]), 2).tolist()


def summarize(dest):
    data = questions()
    partners = donors(data)
    result = {}
    for v in 'CDEF':
        rows = list(map(json.loads, (dest/f'{v}.jsonl').read_text().splitlines()))
        assert len(rows) == len(data)
        pilot = {x['id']:x for x in json.loads((ROOT/f'stage1_{v}/val_200.json').read_text())['qa']}
        reproduced = []
        for i,(r,e) in enumerate(zip(rows, data)):
            assert (r['image'],r['template'],r['id'],r['gold']) == (e['image'], e['template_image'],e['id'],e['solution'])
            if v != 'C':
                assert r['donor']==rows[partners[i]]['id']
            for order,_,mapping in orders(e['problem']):
                for score in r[order].values():
                    assert mapping[max(score['logits'],key=score['logits'].get)] == score['pred']
            if r['id'] in pilot:
                prev = pilot[r['id']]
                if r['original']['full']['pred']==prev['pred'] and (v=='C' or r['original']['delete']['pred']==prev['removed']):
                    reproduced.append(r['id'])
        stats = result[v] = dict(reproduced=len(reproduced))
        if v != 'C':
            stats['grid_auroc'] = roc_auc_score(np.ravel([r['mask'] for r in rows]), np.ravel([r['grid'] for r in rows]))
        for mode in rows[0]['original']:
            info = stats[mode] = {}
            info['order_flips'] = sum(r['original'][mode]['pred'] != r['ab'][mode]['pred'] for r in rows)
            info['both_correct'] = sum(r['original'][mode]['pred']==r['ab'][mode]['pred']==r['gold'] for r in rows)
            for order in ('original','ab'):
                good = np.array([r[order][mode]['pred']==r['gold'] for r in rows],dtype=int)
                full = np.array([r[order]['full']['pred']==r['gold'] for r in rows],dtype=int)
                if mode=='full' and order=='original':
                    if v=='C':
                        baseline = good
                    stats['delta_C_ci_pp'] = interval(good-baseline, rows)
                flips = [r['id'] for r in rows if r[order][mode]['pred']!=r[order]['full']['pred']]
                types = {}
                detection = dict(tp=0, tn=0, fp=0, fn=0, raw_A=0, order_flips=0)
                for r,e,ok in zip(rows,data,good):
                    counts = types.setdefault(r['kind'], [0,0])
                    counts[0] += int(ok)
                    counts[1] += 1
                    if r['kind']=='Anomaly Detection':
                        options = ast.literal_eval(e['problem'][e['problem'].index('{'):])
                        positive = options[r['gold']].startswith('Yes')
                        assert positive == bool(e['mask_path'])
                        detection[('tp' if ok else 'fn') if positive else ('tn' if ok else 'fp')] += 1
                        detection['raw_A'] += int(r[order][mode]['raw']=='A')
                        detection['order_flips'] += int(r['original'][mode]['pred']!=r['ab'][mode]['pred'])
                info[order] = dict(correct=int(good.sum()), types=types, detection=detection,
                    changed_ids=flips, gains=int((good>full).sum()), losses=int((good<full).sum()),
                    delta_full_ci_pp=interval(good-full,rows))
            print(v,mode,info['original']['correct'],info['ab']['correct'],info['order_flips'],
                  len(info['original']['changed_ids']),info['original']['detection'])
        print('replication', stats['reproduced'], 'C diff', stats['delta_C_ci_pp'], 'AUROC',stats.get('grid_auroc'))
    (dest/'summary.json').write_text(json.dumps(result, indent=2))


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('dest', type=Path, nargs='?', default=ROOT/'p0')
    summarize(p.parse_args().dest)
