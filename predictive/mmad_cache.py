"""Prepare MMAD features on the spare card using the original per-rank batches."""
import hashlib
import json
from pathlib import Path
import time

import torch
from torch.utils.data import DataLoader

from .mmad import DEST, PARTS, Images, encode

ROOT = DEST.with_name('mmad_ablations')


def cache_path(root, rank):
    key = hashlib.sha256((root/'manifest.json').read_bytes()).hexdigest()
    return root/'vision'/f'{key}.{rank}.bf16'


def read_cache(root, rank, n):
    path = cache_path(root, rank)
    if not path.exists():
        return None
    size = n*6*256*3584
    assert path.stat().st_size==size*2
    return torch.from_file(str(path),size=size,dtype=torch.bfloat16).view(n,6,256,3584)


@torch.inference_mode()
def prepare_cache():
    from .full_cache import BASE
    from .model import Stage
    assert (ROOT/'manifest.json').read_bytes()==(DEST/'manifest.json').read_bytes()
    entries = json.loads((ROOT/'manifest.json').read_text())
    stage = Stage(BASE,'C',16,backend='flash_attention_2')
    start = time.monotonic()
    for rank in range(PARTS):
        path = cache_path(ROOT,rank)
        path.parent.mkdir(exist_ok=True)
        data = Images(entries[rank::PARTS])
        if read_cache(ROOT, rank, len(data)) is not None:
            continue
        loader = DataLoader(data,batch_size=8,num_workers=4,pin_memory=True,prefetch_factor=2)
        tmp = path.with_suffix('.partial')
        with tmp.open('wb') as f, torch.autocast('cuda',dtype=torch.bfloat16):
            for i,x in enumerate(loader):
                z = encode(stage,x)
                assert z.dtype==torch.bfloat16 and z.shape==(len(x),6,256,3584)
                assert torch.isfinite(z).all()
                z.contiguous().cpu().view(torch.int16).numpy().tofile(f)
                if i==0:
                    f.flush()
                    test = torch.from_file(str(tmp),size=z.numel(),dtype=z.dtype).view_as(z)
                    assert torch.equal(test,z.cpu())
                if i%25==0:
                    print(rank,i+1,len(loader),round(time.monotonic()-start,1),flush=True)
        assert tmp.stat().st_size==len(data)*6*256*3584*2
        tmp.rename(path)
        print('done',rank,flush=True)


if __name__=='__main__':
    prepare_cache()
