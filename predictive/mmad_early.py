"""Score final R4 in the idle window before all three ablations finish."""
import argparse
import json
import time

import torch
from torch.utils.data import DataLoader

from . import mmad as mm
from .mmad_cache import ROOT, read_cache


@torch.inference_mode()
def early(lane):
    mm.ARMS = mm.ABLATIONS
    records = json.loads((ROOT/'manifest.json').read_text())
    shards = [records[r::mm.PARTS] for r in range(mm.PARTS)]
    banks = [read_cache(ROOT,r,len(data)) for r,data in enumerate(shards)]
    if any(bank is None for bank in banks):
        print('cache incomplete, leaving all batches to standard workers')
        return
    runner = mm.model('R4')
    dest = ROOT/'early'
    dest.mkdir(exist_ok=True)
    start = time.monotonic()
    with torch.autocast('cuda',dtype=torch.bfloat16):
        for rank,bank in enumerate(banks):
            live = mm.encode(runner.stage,next(iter(DataLoader(mm.Images(shards[rank][:8]),batch_size=8))))
            assert torch.equal(bank[:8],live.cpu())
        # Leave the original first batch for single-versus-batched checks.
        for i in range(1+lane,(max(map(len,shards))+7)//8,2):
            for rank,data in enumerate(shards):
                if (ROOT/'R3_0.jsonl').exists() or (ROOT.parent/'full_eval/full_weak_pair.json').exists():
                    print('handing over to four-card evaluation')
                    return
                batch = data[8*i:8*i+8]
                if not batch:
                    continue
                rows = mm.predict(runner,banks[rank][8*i:8*i+8].cuda(),batch)
                path = dest/f'R4_{rank}_{i}.json'
                tmp = path.with_suffix('.tmp')
                tmp.write_text(json.dumps(rows,allow_nan=False))
                tmp.replace(path)
            print('through batch',i,'elapsed',round(time.monotonic()-start,1),flush=True)


if __name__=='__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('lane',type=int,choices=[0,1])
    early(parser.parse_args().lane)
