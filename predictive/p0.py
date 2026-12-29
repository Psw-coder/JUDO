"""Evaluate the fixed stage-1 checkpoints on all held-out QA rows."""
import argparse
import ast
import hashlib
import json
from pathlib import Path
import random
import time

import torch
from torch.nn import functional as F

from .data import picture, target
from .prepare import OUT, sources

ROOT = Path("predictive_runs")
SUFFIX = "\nRespond with the option letter first, then explain."


def questions():
    data = sources()["qa"]
    indices = json.loads((OUT/"split.json").read_text())["val"]["qa"]
    rows = [data[i] for i in indices]
    assert len({e["id"] for e in rows}) == len(rows)
    return rows


def orders(problem):
    i = problem.index("{")
    opts = ast.literal_eval(problem[i:])
    assert str(opts) == problem[i:] and {"A", "B"} <= opts.keys()
    for reverse in (False, True):
        mapping = {k: k for k in opts}
        if reverse:
            mapping.update(A="B", B="A")
        text = problem[:i] + str({k: opts[v] for k, v in mapping.items()})
        yield "ab" if reverse else "original", text + SUFFIX, mapping


def donors(rows):
    # Disjoint pairs ensure a true two-way swap with no repeated donor.
    rng = random.Random(42)
    indices = list(range(len(rows)))
    assert len(rows) % 2 == 0
    for _ in range(10000):
        rng.shuffle(indices)
        pairs = list(zip(indices[::2], indices[1::2]))
        if all(rows[i]["image"] != rows[j]["image"] for i,j in pairs):
            return {a:b for i,j in pairs for a,b in [(i,j),(j,i)]}
    raise ValueError("No cross-image matching found")


def load(variant, run=None):
    from .model import Stage
    from peft import get_peft_model_state_dict, set_peft_model_state_dict
    from safetensors.torch import load_file
    run = run or ROOT/f"stage1_{variant}"
    cfg = json.loads((run/"config.json").read_text())
    assert cfg["variant"] == variant
    assert cfg["audit"]["split_sha256"] == hashlib.sha256((OUT/"split.json").read_bytes()).hexdigest()
    stage = Stage(cfg["model"], variant, cfg["topk"], cfg.get("ablation", "none"), cfg.get("backend", "sdpa"))
    ckpt = run/f"step_{cfg['steps']}"
    weights = load_file(ckpt/"adapter_model.safetensors")
    result = set_peft_model_state_dict(stage.adapter, weights)
    assert not result.unexpected_keys
    loaded = get_peft_model_state_dict(stage.adapter)
    assert loaded.keys() == weights.keys()
    assert all(torch.equal(v.cpu(), weights[k]) for k,v in loaded.items())
    stage.adapter.eval()
    if stage.net is not None:
        stage.net.load_state_dict(torch.load(ckpt/"normality.pt", map_location="cpu", weights_only=True))
        stage.net.eval()
    return stage


def score(stage, images, ev, prompt, mapping):
    output = stage.language(images, ev, prompt)
    values = output[[stage.letters[k] for k in mapping]].tolist()
    logits = dict(zip(mapping, values))
    raw = max(logits, key=logits.get)
    return dict(raw=raw, pred=mapping[raw], logits=logits)


@torch.inference_mode()
def evaluate(variant, dest):
    t0 = time.monotonic()
    torch.manual_seed(42)
    rows = questions()
    swap = donors(rows)
    stage = load(variant)
    print("Loaded", variant, len(rows), "rows", flush=True)
    cache = {}
    with torch.autocast("cuda", dtype=torch.bfloat16):
        for e in rows:
            pair = (e["image"], e["template_image"])
            if pair not in cache:
                q,r,out = stage.visual([picture(pair[0])], picture(pair[1]))
                cache[pair] = ([q[0].clone(), r[0].clone()], out[-1][0].clone() if out else None,
                               out[2][0].tolist() if out else None)
                if len(cache)%25 == 0:
                    print("encoded", len(cache), flush=True)
        with (dest/f"{variant}.jsonl").open("x") as f:
            for i,e in enumerate(rows):
                images,ev,grid = cache[e["image"],e["template_image"]]
                row = dict(id=e["id"], image=e["image"], template=e["template_image"],
                           kind=e["type"], gold=e["solution"])
                modes = {"full":ev}
                if ev is not None:
                    other = rows[swap[i]]
                    donor = cache[other["image"],other["template_image"]][1]
                    noise = torch.randn(ev.shape, device=ev.device, dtype=torch.float32)
                    noise = F.normalize(noise, dim=-1)*ev.float().norm(dim=-1, keepdim=True)
                    modes.update(zero=torch.zeros_like(ev), swap=donor, random=noise.to(ev), delete=None)
                    row.update(donor=other["id"], grid=grid, mask=target(e["mask_path"]).tolist())
                for key,prompt,mapping in orders(e["problem"]):
                    row[key] = {k:score(stage, images, tok, prompt, mapping) for k,tok in modes.items()}
                print(json.dumps(row, allow_nan=False), file=f, flush=True)
                if (i+1)%20 == 0:
                    print("scored", i+1, "elapsed", round(time.monotonic()-t0,1), flush=True)
    print("done", variant, round(time.monotonic()-t0,1))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("variant", choices=list("CDEF"))
    p.add_argument("dest", type=Path)
    args = p.parse_args()
    args.dest.mkdir(parents=True, exist_ok=True)
    evaluate(args.variant, args.dest)
