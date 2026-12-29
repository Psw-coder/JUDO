"""Run identical full QA and same-class paired interventions on P1 and pilot runs."""
import argparse
import json
from statistics import mean

import torch
from sklearn.metrics import roc_auc_score

from .data import picture, target
from .p0 import ROOT, load, orders, questions, score
from .prepare import OUT


def paired(stage, triple):
    normal, bad, ref = triple
    obs, refs, outputs = stage.visual([picture(normal), picture(bad)], picture(ref))
    tokens = outputs[-1] if outputs else None
    row = dict(paths=triple, full=stage.pair_logits(obs, refs, tokens).tolist())
    if outputs:
        row['swap'] = stage.pair_logits(obs, refs, tokens, swap=True).tolist()
    return row


def qa(stage, e):
    q, r, outputs = stage.visual([picture(e['image'])], picture(e['template_image']))
    tokens = outputs[-1][0] if outputs else None
    row = dict(id=e['id'], kind=e['type'], gold=e['solution'])
    for key, prompt, mapping in orders(e['problem']):
        row[key] = score(stage, [q[0],r[0]], tokens, prompt, mapping)['pred']
    if outputs:
        row.update(grid=outputs[2][0].tolist(), mask=target(e['mask_path']).tolist())
    return row


def summarize(rows, pairs):
    metrics = dict(n_qa=len(rows), n_pairs=len(pairs),
                   qa_acc=mean(x['original']==x['gold'] for x in rows),
                   ab_acc=mean(x['ab']==x['gold'] for x in rows),
                   ab_changed=mean(x['original']!=x['ab'] for x in rows))
    for kind in sorted({x['kind'] for x in rows}):
        metrics[kind] = mean(x['original']==x['gold'] for x in rows if x['kind']==kind)
    if 'grid' in rows[0]:
        y = [v for x in rows for v in x['mask']]
        if len(set(y))==2:
            metrics['grid_auroc'] = float(roc_auc_score(y,[v for x in rows for v in x['grid']]))
    for mode in ('full','swap'):
        if mode not in pairs[0]:
            continue
        scores = [x[mode] for x in pairs]
        metrics[mode] = dict(normal_acc=mean(a<0 for a,b in scores),
                             anomaly_acc=mean(b>0 for a,b in scores),
                             pair_acc=mean(a<0<b for a,b in scores),
                             gap=mean(b-a for a,b in scores))
    if 'swap' in metrics:
        metrics['gap_drop'] = metrics['full']['gap'] - metrics['swap']['gap']
    return metrics


@torch.inference_mode()
def evaluate(name, smoke=False):
    run = ROOT/name
    variant = json.loads((run/'config.json').read_text())['variant']
    stage = load(variant, run)
    triples = json.loads((OUT/'p1_pairs.json').read_text())['test']
    entries = questions()
    if smoke:
        entries, triples = entries[:2], triples[:2]
    rows, pairs = [], []
    with torch.autocast('cuda', dtype=torch.bfloat16):
        for fn, data, dest in [(qa, entries, rows), (paired, triples, pairs)]:
            for e in data:
                dest.append(fn(stage,e))
                if len(dest)%20 == 0:
                    print(name,fn.__name__,len(dest),flush=True)
    metrics = summarize(rows, pairs)
    if name.startswith('stage1_'):
        prev = {x['id']:x for x in map(json.loads,(ROOT/'p0'/f'{variant}.jsonl').read_text().splitlines())}
        assert all(x[k]==prev[x['id']][k]['full']['pred'] for x in rows for k in ['original','ab'])
    print(name,metrics,flush=True)
    if not smoke:
        output = ROOT/'p1_eval'
        output.mkdir(exist_ok=True)
        tmp = output/f'{name}.tmp'
        tmp.write_text(json.dumps(dict(metrics=metrics, qa=rows, pairs=pairs), allow_nan=False))
        tmp.replace(output/f'{name}.json')


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('name')
    p.add_argument('--smoke', action='store_true')
    args = p.parse_args()
    evaluate(args.name, args.smoke)
