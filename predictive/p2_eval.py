"""Calibrate on fresh MMAD pairs and freeze each cutoff before scoring test data."""
import argparse
import json
from statistics import mean

import numpy as np
import torch
from sklearn.metrics import roc_auc_score

from .p0 import ROOT, load, questions
from .p1_eval import paired, qa, summarize
from .prepare import OUT


def metrics(scores, cutoff):
    normal, bad = np.asarray(scores).T
    tn, tp = normal < cutoff, bad > cutoff
    return dict(balanced=float((tn.mean()+tp.mean())/2),
                normal=float(tn.mean()), anomaly=float(tp.mean()), pair=float((tn & tp).mean()))


def fit(scores):
    values = np.unique(scores)
    mid = (values[1:]+values[:-1])/2
    candidates = [0., values[0]-1., *mid, values[-1]+1.]
    return float(max(candidates, key=lambda t:(metrics(scores,t)['balanced'], -abs(t))))


def evaluate_pairs(rows, threshold):
    result = {}
    for mode in ('full','swap'):
        if mode not in rows[0]:
            continue
        scores = np.asarray([r[mode] for r in rows])
        result[mode] = dict(zero=metrics(scores,0.), calibrated=metrics(scores,threshold),
                            auc=float(roc_auc_score(np.tile([0,1],len(rows)),scores.ravel())),
                            rank=float(np.mean(scores[:,1] > scores[:,0])))
    return result


@torch.inference_mode()
def run(name):
    root = ROOT/name
    cfg = json.loads((root/'config.json').read_text())
    stage = load(cfg['variant'], root)
    dest = ROOT/('full_eval' if name.startswith('full_') else 'p2_eval')
    dest.mkdir(exist_ok=True)
    data = json.loads((OUT/'p2_pairs.json').read_text())
    predictions = {}
    with torch.autocast('cuda', dtype=torch.bfloat16):
        for part in ('cal','test'):
            rows = predictions[part] = []
            with (dest/f'{name}_{part}.jsonl').open('w') as f:
                for triple in data[part]:
                    row = paired(stage,triple)
                    rows.append(row)
                    print(json.dumps(row,allow_nan=False), file=f, flush=True)
            if part=='cal':
                threshold = fit([r['full'] for r in rows])
                (dest/f'{name}.threshold').write_text(str(threshold))
                print(name, 'threshold locked', threshold, flush=True)
        if name.startswith(('p2_', 'full_')):
            answers = [qa(stage,e) for e in questions()]
        else:
            answers = json.loads((ROOT/'p1_eval'/f'{name}.json').read_text())['qa']
    assert [a['id'] for a in answers]==[e['id'] for e in questions()]
    summary = summarize(answers, predictions['test'])
    summary.update(threshold=threshold, scores=evaluate_pairs(predictions['test'],threshold))
    print(name, summary, flush=True)
    tmp = dest/f'{name}.tmp'
    tmp.write_text(json.dumps(dict(metrics=summary,qa=answers),allow_nan=False))
    tmp.replace(dest/f'{name}.json')


if __name__=='__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('name')
    run(parser.parse_args().name)
