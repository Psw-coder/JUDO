import json
import time
import torch
from .full_batch import Runner, schedule, OUT
from .prepare import sources
from .model import Stage
from .full_cache import BASE

torch.manual_seed(42)
stage = Stage(BASE,'F',16,'exchange','flash_attention_2')
run = Runner(stage)
data = sources()
split = json.loads((OUT/'split.json').read_text())['train']
batches = schedule(data,split,42)
print(len(batches),sum(len(ids) for k,ids in batches))
for kind in ['qa','real','domain','pair']:
    if kind=='pair':
        rows = list(run.triples.values())[:8]
        sizes = [1,2,4]
    else:
        rows = [data[kind][i] for i in next(ids for k,ids in batches if k==kind and len(ids)==32)]
        sizes = [1,8,16] if kind!='domain' else [1,16,32]
    for b in sizes:
        stage.adapter.zero_grad(set_to_none=True)
        stage.net.zero_grad(set_to_none=True)
        torch.cuda.reset_peak_memory_stats()
        torch.cuda.synchronize()
        t = time.monotonic()
        with torch.autocast('cuda',dtype=torch.bfloat16):
            loss = run.pairs(rows[:b]) if kind=='pair' else run.examples(kind,rows[:b])
        sum(loss.values()).backward()
        torch.cuda.synchronize()
        print(kind,b,'GiB',round(torch.cuda.max_memory_allocated()/2**30,2),'rows/s',round(b/(time.monotonic()-t),2),{k:v.item() for k,v in loss.items()})
        if b==1 and kind!='pair':
            with torch.no_grad(),torch.autocast('cuda',dtype=torch.bfloat16):
                ref = stage.example(kind,rows[0])
            print('original sft',ref['sft'].item())
