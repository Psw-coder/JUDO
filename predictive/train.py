"""Single GPU pilot. Run from the JUDO root after python -m predictive.prepare."""
import argparse
from collections import defaultdict
import json
import os
from pathlib import Path
import random
from statistics import mean
import time

import torch

from .prepare import OUT, sources


def schedule(variant, rng):
    while True:
        tasks = ['real']*5 + ['domain']*5 + ['qa']*4
        if variant != 'C':
            tasks += ['synthetic']*6
        rng.shuffle(tasks)
        yield from tasks


@torch.no_grad()
def validate(stage, data, val, args, output, step):
    from sklearn.metrics import roc_auc_score
    rng = random.Random(args.seed+1)
    stage.adapter.eval()
    if stage.net:
        stage.net.eval()
    with torch.autocast('cuda', dtype=torch.bfloat16):
        rows = [stage.example('qa', data['qa'][i], True)
                for i in rng.sample(val['qa'], args.val_qa)]
        pairs = [stage.synthetic(rng.choice(val['normal_groups']), rng, True)
                 for _ in range(args.val_pairs)]
    (output / f'val_{step}.json').write_text(json.dumps(dict(qa=rows, pairs=pairs), allow_nan=False))
    metrics = {k: mean(p[k] for p in pairs) for k in pairs[0]}
    metrics['qa_acc'] = mean(x['pred']==x['gold'] for x in rows)
    metrics['by_type'] = {}
    for k in sorted({x['kind'] for x in rows}):
        group = [x for x in rows if x['kind']==k]
        metrics['by_type'][k] = [sum(x['pred']==x['gold'] for x in group), len(group)]
    if stage.net:
        metrics['removed_acc'] = mean(x['removed']==x['gold'] for x in rows)
        metrics['changed'] = mean(x['pred']!=x['removed'] for x in rows)
        y = [v for x in rows for v in x['mask']]
        if len(set(y)) == 2:
            metrics['grid_auroc'] = float(roc_auc_score(y, [v for x in rows for v in x['scores']]))
        stage.net.train()
    stage.adapter.train()
    stage.base.visual.eval()
    return metrics


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--variant', choices=list('CDEF'), default='F')
    p.add_argument('--model', default='models/Qwen2.5-VL-7B-Instruct')
    p.add_argument('--run', required=True)
    p.add_argument('--steps', type=int, default=200)
    p.add_argument('--every', type=int, default=50)
    p.add_argument('--val-qa', type=int, default=32)
    p.add_argument('--val-pairs', type=int, default=8)
    p.add_argument('--seed', type=int, default=42)
    p.add_argument('--topk', type=int, choices=[16,32], default=16)
    p.add_argument('--ablation', choices=['none','direct','no_reg','hard','real_pair','no_pair','mixed','exchange'], default='none')
    args = p.parse_args()
    required = dict(direct='D', no_reg='D', hard='F', real_pair='F',
                    no_pair='E', mixed='F', exchange='F')
    if args.ablation in required and args.variant != required[args.ablation]:
        p.error(f'{args.ablation} requires {required[args.ablation]}')
    synthetic_count = 0
    pair_rng = random.Random(args.seed+17)
    triples = json.loads((OUT/'p1_pairs.json').read_text())['train'] if args.ablation in ('real_pair','mixed','exchange') else None
    from .model import Stage
    torch.manual_seed(args.seed)
    rng = random.Random(args.seed)
    tasks = schedule(args.variant, random.Random(args.seed))
    data = sources()
    split = json.loads((OUT/'split.json').read_text())
    train = split['train']
    output = Path('predictive_runs')/args.run
    output.mkdir(exist_ok=False)
    started = time.monotonic()
    weights = dict(sft=1., pred=1., loc=1., inv=.2, pair=.2)
    if args.ablation == 'exchange':
        weights['exchange'] = .2
    info = dict(**vars(args), torch=torch.__version__, gpu=torch.cuda.get_device_name(),
                visible=os.getenv('CUDA_VISIBLE_DEVICES'), pid=os.getpid(), weights=weights,
                audit=json.loads((OUT/'audit.json').read_text()))
    (output/'config.json').write_text(json.dumps(info, indent=2))
    def log(**fields):
        row = json.dumps(dict(elapsed=round(time.monotonic()-started, 2), **fields), allow_nan=False)
        print(row, flush=True)
        with (output/'metrics.jsonl').open('a') as f:
            print(row, file=f)

    witness = torch.randn(8, 8, device='cuda')
    assert torch.isfinite(witness @ witness).all()
    log(event='cuda', witness=float((witness@witness).sum()), pid=os.getpid())
    stage = Stage(args.model, args.variant, args.topk, args.ablation)
    lora = [p for p in stage.adapter.parameters() if p.requires_grad]
    groups = [dict(params=lora, lr=2e-5)]
    check = {'lora': lora}
    if stage.net:
        groups.append(dict(params=list(stage.net.parameters()), lr=2e-4))
        for k in ['blocks', 'predict', 'residual', 'loc', 'evidence']:
            if hasattr(stage.net, k):
                check[k] = list(getattr(stage.net, k).parameters())
    params = [p for g in groups for p in g['params']]
    optim = torch.optim.AdamW(groups)
    for step in range(args.steps+1):
        if step:
            optim.zero_grad(set_to_none=True)
            kinds = []
            terms = defaultdict(list)
            real_pairs = 0
            for _ in range(4):
                kind = next(tasks)
                kinds.append(kind)
                with torch.autocast('cuda', dtype=torch.bfloat16):
                    if kind == 'synthetic':
                        synthetic_count += 1
                        use_real = triples and (args.ablation=='real_pair' or synthetic_count%2 == 0)
                        triple = pair_rng.choice(triples) if use_real else None
                        real_pairs += int(triple is not None)
                        losses = stage.synthetic(rng.choice(train['normal_groups']), rng, triple=triple)
                    else:
                        losses = stage.example(kind, data[kind][rng.choice(train[kind])])
                    loss = sum(weights[k]*v for k,v in losses.items())
                (loss/4).backward()
                for k, v in losses.items():
                    terms[k].append(float(v.detach()))
            grad = torch.nn.utils.clip_grad_norm_(params, 1., error_if_nonfinite=True)
            norms = {k: sum(float(p.grad.norm()) for p in ps if p.grad is not None)
                     for k, ps in check.items()} if step <= 5 else {}
            if step == 1 and args.ablation != 'none':
                if not all(v > 0 for v in norms.values()):
                    raise RuntimeError(f"First step has missing gradients: {norms}")
            optim.step()
            log(event='train', step=step, kinds=kinds, real_pairs=real_pairs, grad=float(grad), modules=norms,
                losses={k:mean(v) for k,v in terms.items()},
                peak_gib=round(torch.cuda.max_memory_allocated()/2**30, 2))
        if step % args.every == 0 or step == args.steps:
            if step:
                dest = output/f'step_{step}'
                stage.adapter.save_pretrained(dest, save_embedding_layers=False)
                if stage.net:
                    torch.save(stage.net.state_dict(), dest/'normality.pt')
                torch.save(optim.state_dict(), output/'optimizer.tmp')
                (output/'optimizer.tmp').replace(output/'optimizer.pt')
            log(event='val', step=step, **validate(stage, data, split['val'], args, output, step))
    log(event='done', step=args.steps)


if __name__ == '__main__':
    main()
