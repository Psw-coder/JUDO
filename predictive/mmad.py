"""Paired full-MMAD evaluation for the three supervised checkpoints."""
import argparse
import gc
import hashlib
import json
from pathlib import Path
import random
import time
from collections import defaultdict
from statistics import mean

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset

from .data import ROOT, picture
from .heads import views
from .p0 import SUFFIX, load
from .prepare import OUT

DEST = Path('predictive_runs/mmad')
ARMS = {'R0':'full_sft','R1':'full_predict','R2':'full_pair'}
ABLATIONS = {'R3':'full_sft_pair','R4':'full_spatial','R5':'full_weak_pair'}
PARTS = 4


def prepare():
    rng = random.Random(42)
    original = json.loads((ROOT/'MMAD/mmad.json').read_text())
    clean = json.loads((OUT/'mmad_clean.json').read_text())
    entries = []
    for image, meta in original.items():
        ref = rng.choice(clean.get(image,meta)['random_templates'])
        assert image != ref and all((ROOT/'MMAD'/x).is_file() for x in (image,ref))
        qs = []
        for i,q in enumerate(meta['conversation']):
            items = list(q['Options'].items())
            rng.shuffle(items)
            options = {chr(65+j):v for j,(_,v) in enumerate(items)}
            gold = next(chr(65+j) for j,(k,_) in enumerate(items) if k==q['Answer'])
            assert options[gold]==q['Options'][q['Answer']] and len(items) in (2,4)
            qs.append(dict(id=f'{image}#{i}',kind=q['type'],question=q['Question'],
                           options=options,gold=gold))
        entries.append(dict(image=image,ref=ref,clean=image in clean,qa=qs))
    rng.shuffle(entries)
    assert len(entries)==8366 and sum(len(e['qa']) for e in entries)==39670
    DEST.mkdir(exist_ok=True)
    content = json.dumps(entries,ensure_ascii=False).encode()
    if ARMS == ABLATIONS:
        assert content == Path('predictive_runs/mmad/manifest.json').read_bytes()
    path = DEST/'manifest.json'
    if path.exists():
        assert path.read_bytes()==content
    else:
        path.write_bytes(content)
    print('manifest',hashlib.sha256(content).hexdigest(),len(entries),sum(e['clean'] for e in entries))


class Images(Dataset):
    def __init__(self, entries):
        self.entries = entries

    def __len__(self):
        return len(self.entries)

    def __getitem__(self, i):
        e = self.entries[i]
        q = picture(e['image'])
        return np.stack([np.asarray(im) for im in [q,picture(e['ref']),*views(q)]])


def encode(stage, pixels):
    b = len(pixels)
    proc = stage.processor.image_processor
    x = pixels.cuda(non_blocking=True).float()/255
    x = (x-x.new_tensor(proc.image_mean))/x.new_tensor(proc.image_std)
    x = x.view(6*b,16,2,14,16,2,14,3).permute(0,1,4,2,5,7,3,6)
    x = x.unsqueeze(-3).expand(-1,-1,-1,-1,-1,-1,2,-1,-1).reshape(-1,1176).bfloat16()
    grid = torch.tensor([[1,32,32]]*(6*b),device='cuda')
    return stage.base.visual(x,grid_thw=grid).reshape(b,6,256,-1)


def predict(runner, z, entries):
    # Masked features are never input to the baseline's language model.
    ev = runner.net(z[:,0],z[:,2:],z[:,1])[-1] if runner.net else None
    questions = [(i,q) for i,e in enumerate(entries) for q in e['qa']]
    idx = torch.tensor([i for i,q in questions],device='cuda')
    prompts = [q['question']+' \n Choice: \n '+str(q['options'])+SUFFIX for _,q in questions]
    texts = [runner.text(2,p,None) for p in prompts]
    out = runner.language(z[idx,:2],ev[idx] if ev is not None else None,texts)
    scores = out[:,[runner.stage.letters[c] for c in 'ABCD']].tolist()
    rows = []
    for (_,q),values in zip(questions,scores):
        logits = dict(zip(q['options'],values))
        rows.append(dict(id=q['id'],pred=max(logits,key=logits.get),logits=logits))
    return rows


def model(arm):
    from .full_batch import Runner
    run = Path('predictive_runs')/ARMS[arm]
    cfg = json.loads((run/'config.json').read_text())
    stage = load(cfg['variant'],run)
    return Runner(stage,language_only=True)


@torch.inference_mode()
def worker(rank):
    entries = json.loads((DEST/'manifest.json').read_text())[rank::PARTS]
    bank = None
    if ARMS == ABLATIONS:
        from .mmad_cache import read_cache
        bank = read_cache(DEST,rank,len(entries))
    if bank is None:
        batches = iter(DataLoader(Images(entries),batch_size=8,num_workers=4,
                                  pin_memory=True,prefetch_factor=2))
    else:
        print('using frozen vision cache',rank,flush=True)
    nbatches = (len(entries)+7)//8
    cache = []
    for arm in ARMS:
        start = time.monotonic()
        runner = model(arm)
        print(arm,'loaded',len(entries),'images',flush=True)
        path = DEST/f'{arm}_{rank}.jsonl'
        if path.exists():
            raise FileExistsError(path)
        count = 0
        with path.open('x') as f, torch.autocast('cuda',dtype=torch.bfloat16):
            for i in range(nbatches):
                batch = entries[i*8:i*8+8]
                if arm==next(iter(ARMS)):
                    if bank is None:
                        cache.append(encode(runner.stage,next(batches)))
                    else:
                        cache.append(bank[i*8:i*8+8].cuda())
                        if i==0:
                            live = encode(runner.stage,next(iter(DataLoader(Images(batch),batch_size=8))))
                            assert torch.equal(cache[i],live), 'vision cache mismatch'
                z = cache[i]
                early = DEST/'early'/f'{arm}_{rank}_{i}.json'
                if arm=='R4' and i and early.is_file():
                    rows = json.loads(early.read_text())
                    assert [r['id'] for r in rows]==[q['id'] for e in batch for q in e['qa']]
                else:
                    rows = predict(runner,z,batch)
                if i==0:
                    # Check the padding logic against individual decisions on identical features.
                    e = batch[0]
                    ev = runner.net(z[:,0],z[:,2:],z[:,1])[-1][0] if runner.net else None
                    for q,row in zip(e['qa'],rows):
                        text = q['question']+' \n Choice: \n '+str(q['options'])+SUFFIX
                        one = runner.stage.language([z[0,0],z[0,1]],ev,text)
                        delta = max(abs(float(one[runner.stage.letters[k]])-v) for k,v in row['logits'].items())
                        print('single vs batch max logit diff',delta,flush=True)
                        assert delta < 1.
                f.write(''.join(json.dumps(x,allow_nan=False)+'\n' for x in rows))
                f.flush()
                count+=len(rows)
                if i%10==0:
                    print(arm,i+1,nbatches,count,round(count/(time.monotonic()-start),2),'QA/s',flush=True)
        assert count==sum(len(e['qa']) for e in entries)
        print('done',arm,count,flush=True)
        runner.text.cache_clear()
        del runner
        gc.collect()
        torch.cuda.empty_cache()


def report():
    entries = json.loads((DEST/'manifest.json').read_text())
    result = {}
    for arm in ARMS:
        paths = [DEST/f'{arm}_{r}.jsonl' for r in range(PARTS)]
        rows = [json.loads(s) for f in paths if f.exists()
                for s in f.read_text().splitlines(True) if s.endswith('\n')]
        print(arm,len(rows),'/ 39670')
        if len(rows)!=39670:
            continue
        preds = {x['id']:x['pred'] for x in rows}
        assert len(preds)==39670
        result[arm] = {}
        for split in ['all','clean']:
            cells = defaultdict(lambda:defaultdict(list))
            total = []
            for e in entries:
                if split=='clean' and not e['clean']:
                    continue
                ds = e['image'].split('/')[0].replace('DS-MVTec','MVTec-AD')
                for q in e['qa']:
                    key = q['kind']
                    if key in ('Object Details','Object Structure'):
                        key='Object Analysis'
                    if key=='Anomaly Detection':
                        key+=' '+q['options'][q['gold']].strip('. ').lower()
                    assert preds[q['id']] in q['options']
                    ok = preds[q['id']]==q['gold']
                    cells[ds][key].append(ok)
                    total.append(ok)
            metrics = {}
            for ds,cell in cells.items():
                m = {k:mean(v) for k,v in cell.items()}
                m['Anomaly Detection'] = (m.pop('Anomaly Detection yes')+m.pop('Anomaly Detection no'))/2
                assert len(m)==7
                metrics[ds]=m
            macro = {k:mean(m[k] for m in metrics.values()) for k in next(iter(metrics.values()))}
            result[arm][split]=dict(n=len(total),correct=sum(total),micro=mean(total),
                                    macro=mean(macro.values()),tasks=macro,datasets=metrics)
            print(split,len(total),mean(total),mean(macro.values()))
    if len(result)==len(ARMS):
        (DEST/'summary.json').write_text(json.dumps(result,indent=2))


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('action',choices=['prepare','worker','status'])
    p.add_argument('--rank',type=int,choices=range(PARTS))
    p.add_argument('--ablations',action='store_true')
    args=p.parse_args()
    if args.ablations:
        ARMS = ABLATIONS
        DEST = DEST.with_name('mmad_ablations')
    if args.action=='prepare':
        prepare()
    elif args.action=='worker':
        worker(args.rank)
    else:
        report()
