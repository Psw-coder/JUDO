"""Sharded frozen Qwen vision features shared by all formal runs."""
import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset

from .data import picture
from .heads import views
from .prepare import OUT, sources

CACHE = Path('predictive_runs/full_cache')
BASE = 'models/Qwen2.5-VL-7B-Instruct'


def manifest():
    data = sources()
    split = json.loads((OUT/'split.json').read_text())['train']
    images, masked = set(), set()
    for kind in data:
        for i in split[kind]:
            row = data[kind][i]
            path = row.get('image_path',row.get('image'))
            images.add(path)
            if kind != 'domain':
                masked.add(path)
                images.add(row.get('normal_image_path',row.get('template_image')))
    for a,b,c in json.loads((OUT/'p1_pairs.json').read_text())['train']:
        images.update((a,b,c))
        masked.update((a,b))
    items = []
    for path in sorted(images):
        items.append((path,0))
        if path in masked:
            items.extend((path,i) for i in range(1,5))
    CACHE.mkdir(exist_ok=False)
    (CACHE/'index.json').write_text(json.dumps(items))
    print(len(images),len(masked),len(items),len(items)*256*3584*2/2**30)


class Pixels(Dataset):
    def __init__(self, items):
        self.items = items

    def __len__(self):
        return len(self.items)

    def __getitem__(self, i):
        path, k = self.items[i]
        if getattr(self,'path',None) != path:
            self.img = picture(path)
            self.path = path
            self.masked = None
        if k and self.masked is None:
            self.masked = views(self.img)
        return np.array(self.masked[k-1] if k else self.img)


def bank(i, n):
    return torch.from_file(str(CACHE/f'part{i}.bf16'),shared=True,size=n*256*3584,
                           dtype=torch.bfloat16).view(n,256,3584)


@torch.no_grad()
def encode(rank):
    from .model import Stage
    items = json.loads((CACHE/'index.json').read_text())
    size = (len(items)+3)//4
    ds = Pixels(items[rank*size:(rank+1)*size])
    loader = DataLoader(ds,batch_size=48,num_workers=6,pin_memory=True,prefetch_factor=3)
    batches = iter(loader)
    torch.manual_seed(42)
    stage = Stage(BASE,'C',16,backend='flash_attention_2')
    proc = stage.processor.image_processor
    mean = torch.tensor(proc.image_mean,device='cuda')
    std = torch.tensor(proc.image_std,device='cuda')
    dest = bank(rank,len(ds))
    start = time.monotonic()
    offset = 0
    for i,pixels in enumerate(batches):
        b = len(pixels)
        x = (pixels.cuda(non_blocking=True).float()/255.-mean)/std
        # Preserve Qwen's temporal duplication, 14px patches and 2x2 merger ordering.
        x = x.view(b,16,2,14,16,2,14,3).permute(0,1,4,2,5,7,3,6)
        x = x.unsqueeze(-3).expand(-1,-1,-1,-1,-1,-1,2,-1,-1).reshape(-1,1176).bfloat16()
        grid = torch.tensor([[1,32,32]]*b,device='cuda')
        if not i:
            check = proc(images=[p.numpy() for p in pixels[:2]], return_tensors='pt', do_resize=False)
            assert torch.equal(check.pixel_values.bfloat16(),x[:2048].cpu())
        z = stage.base.visual(x, grid_thw=grid).reshape(b,256,3584)
        if not i:
            from PIL import Image
            ref = stage.encode([Image.fromarray(pixels[0].numpy())])
            sim = torch.cosine_similarity(ref.float(),z[:1].float(),dim=-1).mean().item()
            print('batch vs single cosine',sim)
            assert sim > .99
            rev = stage.base.visual(x.view(b,1024,-1).flip(0).flatten(0,1), grid_thw=grid).reshape_as(z)
            assert torch.equal(z, rev.flip(0)), "feature depends on batch order"
        assert torch.isfinite(z).all()
        dest[offset:offset+b].copy_(z)
        offset += b
        if i%10==0 or offset==len(ds):
            print(rank,offset,len(ds),round(offset/(time.monotonic()-start),1),'img/s')
    assert offset==len(ds)
    (CACHE/f'done{rank}').write_text(str(offset))


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--rank',type=int)
    args=parser.parse_args()
    manifest() if args.rank is None else encode(args.rank)
