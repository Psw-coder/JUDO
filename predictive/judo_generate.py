"""Run the frozen JUDO reproduction protocol on step-1664 predictive checkpoints."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from functools import lru_cache
import hashlib
import json
from pathlib import Path
import re
import sys
import time

from PIL import Image
import torch

from .data import ROOT, SIZE
from .heads import views
from .p0 import load

REPRO = Path('reproduction/JUDO_7B_rkGkxlsy')
sys.path.insert(0,str((REPRO/'eval').resolve()))
import eval_seg_mult as official
from score_7task import mean_task_scores
from transformers import AutoProcessor, AutoTokenizer

OUT = Path('predictive_runs/judo_generate')
ARMS = {'R2':'full_pair','R3':'full_sft_pair'}
MANIFEST = REPRO/'data/mmad_full.jsonl'
BATCH = 16
WORLD = 4


def read(path):
    with path.open() as f:
        return [json.loads(x) for x in f if x.strip()]


@lru_cache(maxsize=384)
def image(path):
    with Image.open(ROOT/'MMAD'/path) as x:
        return x.convert('RGB').resize((512,512),Image.LANCZOS)


class Generator:
    """Keep the reference engine's tokenizer, generation settings and decoding."""
    def __init__(self, stage):
        self.stage = stage

    @torch.inference_mode()
    def generate(self,input_ids,attention_mask,**kwargs):
        model = self.stage.base
        ids,mask = input_ids,attention_mask
        hook = None
        calls = []
        if self.ev is not None:
            ends = (ids==model.config.vision_end_token_id)
            assert (ends.sum(1)==2).all()
            insert = ends.nonzero()[:,1].view(-1,2)[:,1:]+1
            n = self.ev.size(1)
            # Repeat a token already in every prompt so repetition penalty
            # sees exactly the same token set. Replace its embedding at prefill.
            cols = torch.arange(ids.size(1)+n,device=ids.device)[None]
            index = (cols - (cols>=insert+n)*n)
            positions = (cols>=insert)&(cols<insert+n)
            index = torch.where(positions,insert-1,index)
            ids,mask = ids.gather(1,index),mask.gather(1,index)
            assert torch.equal(ids[~positions].reshape_as(input_ids),input_ids)
            def inject(module, args, output):
                if output.size(1)==ids.size(1):
                    output[positions] = (.1*self.ev).flatten(0,1).to(output)
                    calls.append(1)
                return output
            hook = model.get_input_embeddings().register_forward_hook(inject)
        try:
            out = model.generate(input_ids=ids,attention_mask=mask,**kwargs)
        finally:
            if hook is not None:
                hook.remove()
        assert len(calls)==int(self.ev is not None)
        new = out[:,ids.size(1):]
        self.decoded = self.tokenizer.batch_decode(new,skip_special_tokens=True)
        return torch.cat([input_ids,new],dim=1)


class Engine(official.OptimizedMultiGPUEngine):
    def _load_models(self):
        run = Path('predictive_runs')/ARMS[self.model_path]
        cfg = json.loads((run/'config.json').read_text())
        assert cfg['steps']==1664 and cfg['backend']=='flash_attention_2'
        stage = load(cfg['variant'],run)
        assert (stage.net is not None)==(self.model_path=='R2')
        gen = Generator(stage)
        self.models[0] = gen
        processor = AutoProcessor.from_pretrained('weights',local_files_only=True)
        processor.tokenizer.padding_side='left'
        self.processors[0] = processor
        gen.tokenizer = self.tokenizers[0] = AutoTokenizer.from_pretrained('weights',local_files_only=True)
        assert gen.tokenizer.get_vocab()==stage.tok.get_vocab()
        assert processor.chat_template==stage.processor.chat_template
        config = json.loads(Path('weights/generation_config.json').read_text())
        for key in ('pad_token_id','eos_token_id','repetition_penalty'):
            assert getattr(stage.base.generation_config,key)==config[key]

    @torch.inference_mode()
    def run(self,chunk):
        gen = self.models[0]
        gen.ev = None
        if gen.stage.net is not None:
            # Only the predictor needs a fixed 16x16 grid. The main two
            # images are passed through JUDO's full 512px input pipeline.
            with torch.autocast('cuda',dtype=torch.bfloat16):
                ev = []
                for q,r,*_ in chunk:
                    q,r = [x.resize((SIZE,SIZE),Image.Resampling.BICUBIC) for x in (q,r)]
                    _,_,out = gen.stage.visual([q],r)
                    ev.append(out[-1])
                gen.ev = torch.cat(ev)
                assert gen.ev.shape==(len(chunk),17,3584) and torch.isfinite(gen.ev).all()
        rows = super()._run_chunk(chunk,0)
        assert len(rows)==len(gen.decoded)==len(chunk)
        for row,text in zip(rows,gen.decoded):
            row['answer_tag'] = bool(re.search(r'<answer>([A-D])</answer>',text))
            row['raw_output'] = text
        return rows


def validate(rows,items):
    assert len(rows)<=len(items)
    for r,x in zip(rows,items):
        for k in ('id','image','template','correct_answer','question_type','train_query'):
            assert r[k]==x[k],(k,x['id'])
        assert r['question']==x['qa']['text']


def work(arm,lane):
    data = read(MANIFEST)
    official.SYSTEM_PROMPT = official.make_system_prompt(16,16)
    engine = Engine(arm,num_gpus=1,enable_kv_cache=True)
    for rank in (lane,lane+2):
        items = data[rank::WORLD]
        path = OUT/arm/f'full.rank{rank}.jsonl'
        prev = read(path) if path.exists() else []
        validate(prev,items)
        start = time.monotonic()
        with ThreadPoolExecutor(max_workers=8) as pool,path.open('a') as dest:
            def prepare(x):
                return (image(x['image']),image(x['template']),x['qa'],x['image'],
                        x['correct_answer'],x['question_type'])
            for i in range(len(prev),len(items),BATCH):
                group = items[i:i+BATCH]
                rows = engine.run(list(pool.map(prepare,group)))
                assert len(rows)==len(group)
                for row,x in zip(rows,group):
                    row.update(id=x['id'],template=x['template'],train_query=x['train_query'])
                validate(rows,group)
                dest.write(''.join(json.dumps(r,ensure_ascii=False)+'\n' for r in rows))
                dest.flush()
                count=i+len(rows)
                print('progress',arm,rank,count,len(items),round((count-len(prev))/(time.monotonic()-start),3),
                      'QA/s, tags',sum(r['answer_tag'] for r in rows),len(rows),flush=True)


def reference(data):
    rows = []
    for rank in range(WORLD):
        shard = read(REPRO/f'metrics/official/full.rank{rank}.jsonl')
        validate(shard,data[rank::WORLD])
        rows.extend(shard)
    assert len(rows)==len(data)==39670
    actual = mean_task_scores(rows)
    expected = json.loads((REPRO/'metrics/official/full.all.seven_tasks.json').read_text())
    assert actual==expected
    return actual


def report():
    data = read(MANIFEST)
    result = {'JUDO':reference(data)}
    for arm in ARMS:
        rows = []
        for rank in range(WORLD):
            path = OUT/arm/f'full.rank{rank}.jsonl'
            if path.exists():
                shard = read(path)
                validate(shard,data[rank::WORLD])
                rows.extend(shard)
        print(arm,len(rows),'/',len(data))
        if len(rows)==len(data):
            result[arm]=mean_task_scores(rows)
            result[arm]['tagged']=sum(x['answer_tag'] for x in rows)
            result[arm]['heldout']=mean_task_scores([x for x in rows if not x['train_query']])
    for name,r in result.items():
        print(name,r['source_macro'],r['unparsed'])
    if set(ARMS)<=result.keys():
        (OUT/'summary.json').write_text(json.dumps(result,indent=2))


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('action',choices=['check','work','report'])
    p.add_argument('--arm',choices=ARMS)
    p.add_argument('--lane',type=int,choices=[0,1])
    args=p.parse_args()
    if args.action=='check':
        for arm in ARMS:
            (OUT/arm).mkdir(exist_ok=True,parents=True)
        print('manifest',hashlib.sha256(MANIFEST.read_bytes()).hexdigest())
        print('official',reference(read(MANIFEST))['source_macro'])
    elif args.action=='report':
        report()
    else:
        work(args.arm,args.lane)
