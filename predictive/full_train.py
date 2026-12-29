"""Full coverage of the three original supervised sources and matched ablations."""
import argparse
from collections import Counter, defaultdict
import hashlib
import json
import os
from pathlib import Path
import time

import torch
from peft import set_peft_model_state_dict
from safetensors.torch import load_file

from .full_batch import Runner, BATCH, EPOCHS, schedule, task
from .full_cache import BASE, OUT
from .model import Stage
from .prepare import sources

ARMS = dict(sft='C', predict='D', pair='F', exchange='F',
            sft_pair='C', spatial='D', weak_pair='F')


def backward(run, kind, rows, micro):
    stats = defaultdict(float)
    for start in range(0,len(rows),micro):
        part = rows[start:start+micro]
        with torch.autocast('cuda',dtype=torch.bfloat16):
            losses = run.pairs(part) if kind=='pairs' else run.examples(kind,part)
            factor = len(part)/len(rows)
            loss = sum(losses.values())*factor
        loss.backward()
        for k,v in losses.items():
            stats[k] += v.detach()*factor
    return {k:float(v) for k,v in stats.items()}


def update(run, kind, rows, optim, params, limits, first):
    triples = []
    if (run.stage.variant=='F' or run.stage.ablation=='sft_pair') and kind=='qa':
        triples = [run.triples[e['image']] for e in rows if e['type']=='Anomaly Detection'
                   and e['image'] in run.triples]
    active = kind
    while True:
        optim.zero_grad(set_to_none=True)
        try:
            active = kind
            stats = backward(run,kind,rows,limits[kind])
            if triples:
                active = 'pairs'
                stats.update(backward(run,active,triples,limits[active]))
            break
        except torch.cuda.OutOfMemoryError:
            if limits[active] <= 1:
                raise
            limits[active] //= 2
            print('retry same update with smaller microbatch',limits,flush=True)
        optim.zero_grad(set_to_none=True)
        torch.cuda.empty_cache()
    grad = torch.nn.utils.clip_grad_norm_(params,1.,error_if_nonfinite=True)
    if first:
        modules = {'lora':run.stage.adapter}
        if run.net:
            modules.update({k:getattr(run.net,k) for k in ('predict','loc','evidence')})
        norms = {k: float(torch.stack([p.grad.norm() for p in m.parameters() if p.grad is not None]).norm())
                 for k,m in modules.items()}
        assert all(x>0 for x in norms.values()),norms
        print('first gradients',norms)
    optim.step()
    return stats,float(grad),len(triples)


def save(stage,optim,dest,step,limits):
    tmp = dest/f'.writing_{step}'
    stage.adapter.save_pretrained(tmp,save_embedding_layers=False)
    if stage.net:
        torch.save(stage.net.state_dict(),tmp/'normality.pt')
    torch.save(dict(optim=optim.state_dict(),limits=limits,rng=torch.get_rng_state(),
                    cuda=torch.cuda.get_rng_state()),tmp/'state.pt')
    tmp.rename(dest/f'step_{step}')


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('arm',choices=ARMS)
    parser.add_argument('--resume',action='store_true')
    args=parser.parse_args()
    seed=42
    torch.manual_seed(seed)
    data=sources()
    split=json.loads((OUT/'split.json').read_text())['train']
    batches=schedule(data,split,seed)
    for k,n in EPOCHS.items():
        assert Counter(i for kind,ids in batches if kind==k for i in ids)==Counter({i:n for i in split[k]})
    name='full_'+args.arm
    dest=Path('predictive_runs')/name
    dest.mkdir(exist_ok=args.resume)
    ablation=args.arm if args.arm in ('exchange','sft_pair','spatial','weak_pair') else 'none'
    pair_weight=.05 if args.arm=='weak_pair' else .2
    variant=ARMS[args.arm]
    plan=json.dumps(batches)
    info=dict(run=name,variant=variant,ablation=ablation,backend='flash_attention_2',model=BASE,
              topk=16,steps=len(batches),epochs=EPOCHS,effective_batch=BATCH,seed=seed,
              pair_weight=pair_weight if variant=='F' or ablation=='sft_pair' else 0.,
              schedule_sha256=hashlib.sha256(plan.encode()).hexdigest(),
              visible=os.environ['CUDA_VISIBLE_DEVICES'],pid=os.getpid(),
              audit=json.loads((OUT/'audit.json').read_text()))
    if args.arm in ('sft_pair','spatial','weak_pair'):
        baseline=json.loads(Path('predictive_runs/full_pair/config.json').read_text())
        for key in ('schedule_sha256','audit','seed','model','backend','topk','effective_batch','steps'):
            assert baseline[key]==info[key],key
    if args.resume:
        old=json.loads((dest/'config.json').read_text())
        assert old['schedule_sha256']==info['schedule_sha256'] and old['audit']==info['audit']
        assert old['ablation']==ablation and old.get('pair_weight',info['pair_weight'])==info['pair_weight']
    (dest/'config.json').write_text(json.dumps(info,indent=2))
    (dest/'schedule.json').write_text(plan)
    stage=Stage(BASE,variant,16,ablation,info['backend'])
    stage.adapter.train()
    stage.base.visual.eval()
    run=Runner(stage,pair_weight=pair_weight)
    groups=[dict(params=[p for p in stage.adapter.parameters() if p.requires_grad],lr=2e-5)]
    if stage.net:
        groups.append(dict(params=list(stage.net.parameters()),lr=2e-4))
    params=[p for g in groups for p in g['params']]
    optim=torch.optim.AdamW(groups,fused=True)
    limits=dict(domain=32,qa=16,real=16,pairs=4 if args.arm=='exchange' else 8)
    start=0
    if args.resume:
        start=max((int(p.name.split('_')[1]) for p in dest.glob('step_*')),default=0)
        if start:
            ck=dest/f'step_{start}'
            result=set_peft_model_state_dict(stage.adapter,load_file(ck/'adapter_model.safetensors'))
            assert not result.unexpected_keys
            if stage.net:
                stage.net.load_state_dict(torch.load(ck/'normality.pt',map_location='cpu',weights_only=True))
            state=torch.load(ck/'state.pt',map_location='cpu',weights_only=True)
            optim.load_state_dict(state['optim'])
            limits=state['limits']
            torch.set_rng_state(state['rng'])
            torch.cuda.set_rng_state(state['cuda'])
    t0=time.monotonic()
    count=sum(len(ids) for _,ids in batches[:start])
    with (dest/'metrics.jsonl').open('a') as file:
        def log(**fields):
            line=json.dumps(dict(elapsed=round(time.monotonic()-t0,2),**fields),allow_nan=False)
            print(line,flush=True)
            print(line,file=file,flush=True)
        log(event='start',step=start,limits=limits,plan=info['schedule_sha256'])
        for step,(kind,ids) in enumerate(batches[start:],start+1):
            rows=[data[kind][i] for i in ids]
            before=time.monotonic()
            losses,grad,pairs=update(run,kind,rows,optim,params,limits,step==1)
            count+=len(ids)
            log(event='train',step=step,kind=kind,rows=len(ids),seen=count,pairs=pairs,
                limits=limits,grad=grad,losses=losses,seconds=round(time.monotonic()-before,3),
                peak_gib=round(torch.cuda.max_memory_allocated()/2**30,2))
            if step%200==0 or step==len(batches) or step==20:
                save(stage,optim,dest,step,limits)
        log(event='done',step=len(batches),seen=count)


if __name__=='__main__':
    main()
