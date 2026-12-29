"""Batched, causal answer supervision on cached, frozen vision features."""
import json
import random
from functools import lru_cache

import numpy as np
import torch
import torch.nn.functional as F

from .data import target
from .full_cache import CACHE, OUT, bank
from .heads import localization
from .model import PAIR
from .p0 import SUFFIX

EPOCHS = {'real':8, 'domain':2, 'qa':14}
BATCH = 32
mask_grid = lru_cache(None)(target)


def schedule(data, split, seed):
    rng = random.Random(seed)
    batches = []
    for kind, epochs in EPOCHS.items():
        for _ in range(epochs):
            ids = list(split[kind])
            rng.shuffle(ids)
            for start in range(0,len(ids),BATCH*10):
                chunk = ids[start:start+BATCH*10]
                chunk.sort(key=lambda i:sum(map(len,task(kind,data[kind][i]))))
                batches.extend((kind,chunk[j:j+BATCH]) for j in range(0,len(chunk),BATCH))
    rng.shuffle(batches)
    # Check every objective at the first update, including real paired questions.
    i = next(i for i,(k,ids) in enumerate(batches) if k=='qa' and len(ids)==BATCH and
             any(data[k][j]['type']=='Anomaly Detection' and data[k][j]['mask_path'] for j in ids))
    batches[0],batches[i] = batches[i],batches[0]
    return batches


def task(kind,e):
    if kind=='domain':
        return e['problem'],e['solution']
    if kind=='real':
        return ('Compare the two images and describe any defect in the first image.',
                e['gt'] or 'There is no defect in the first image.')
    return e['problem']+SUFFIX, e['solution']+'\n'+e['domain_gt']


class Runner:
    def __init__(self, stage, language_only=False, pair_weight=.2):
        self.stage = stage
        self.pair_weight = pair_weight
        self.base = stage.base
        self.net = stage.net
        self.ropes = {}
        self.ntokens = self.net.topk+1 if self.net else 0
        if language_only:
            return
        items = json.loads((CACHE/'index.json').read_text())
        self.index = {p:i for i,(p,k) in enumerate(items) if k==0}
        self.masked = {p for p,k in items if k==4}
        self.size = (len(items)+3)//4
        self.parts = []
        for r in range(4):
            n = int((CACHE/f'done{r}').read_text())
            assert n==min(self.size,len(items)-self.size*r)
            assert (CACHE/f'part{r}.bf16').stat().st_size==n*256*3584*2
            self.parts.append(bank(r,n))
        self.triples = {b:(a,b,c) for a,b,c in json.loads((OUT/'p1_pairs.json').read_text())['train']}

    def fetch(self, paths, masked=False):
        if masked:
            assert all(p in self.masked for p in paths)
        ids = [self.index[p]+k for p in paths for k in (range(1,5) if masked else [0])]
        return torch.stack([self.parts[i//self.size][i%self.size] for i in ids]).cuda()

    def visual(self, q, r):
        obs = self.fetch(q)
        if not r:
            return obs[:,None],None
        ref = self.fetch(r)
        outputs = None
        if self.net:
            masked = self.fetch(q,True).view(len(q),4,256,-1)
            outputs = self.net(obs, masked, ref)
        return torch.stack([obs,ref],1),outputs

    @lru_cache(None)
    def text(self, n, question, answer):
        intro = 'First image is the query. Second image is the normal reference.\n' if n==2 else ''
        content = [{'type':'image'} for _ in range(n)]+[dict(type='text',text=intro+question)]
        prompt = self.stage.processor.apply_chat_template([dict(role='user',content=content)],
                                                          tokenize=False,add_generation_prompt=True)
        prompt = prompt.replace('<|image_pad|>', '<|image_pad|>'*256)
        tok = self.stage.tok
        prefix = tok.encode(prompt,add_special_tokens=False)
        end = len(prefix)-prefix[::-1].index(self.base.config.vision_end_token_id)
        if n==2:
            prefix[end:end] = [self.stage.letters['A']]*self.ntokens
        labels = tok.encode(answer,add_special_tokens=False)+[tok.eos_token_id] if answer else []
        return torch.tensor(prefix+labels[:-1]), len(prefix)-1, torch.tensor(labels,dtype=torch.long), end

    def language(self, images, ev, texts):
        b,n = images.shape[:2]
        # Right padding follows every supervised position. Causal attention hides it.
        ids = torch.nn.utils.rnn.pad_sequence([x[0] for x in texts],batch_first=True,
                                              padding_value=self.stage.tok.pad_token_id)
        length = ids.size(1)
        end = texts[0][3]
        if n not in self.ropes or self.ropes[n][0].size(-1)<length:
            grid = torch.tensor([[1,32,32]]*n)
            pos,_ = self.base.get_rope_index(ids[:1],image_grid_thw=grid)
            indices = (ids[0]==self.base.config.image_token_id).nonzero().flatten()
            assert indices.numel()==n*256
            self.ropes[n] = pos.cuda(),indices.cuda()
        pos,indices = self.ropes[n]
        pos = pos[:,:,:length].expand(3,b,length)
        embeds = self.base.get_input_embeddings()(ids.cuda())
        embeds[:,indices] = images.flatten(1,2).to(embeds)
        if ev is not None:
            embeds[:,end:end+self.ntokens] = (.1*ev).to(embeds)
        hidden = self.base.model(inputs_embeds=embeds,position_ids=pos,use_cache=False).last_hidden_state
        if not texts[0][2].numel():
            # Read the final real prompt token, before any right padding.
            last = torch.tensor([x[1] for x in texts],device=hidden.device)
            return self.base.lm_head(hidden[torch.arange(b,device=hidden.device),last]).float()
        selected = torch.cat([hidden[j,start:start+len(y)] for j,(_,start,y,_) in enumerate(texts)])
        labels = torch.cat([x[2] for x in texts]).cuda()
        # Only answer positions contribute to the loss.
        logits = self.base.lm_head(selected).float()
        ce = F.cross_entropy(logits,labels,reduction='none')
        return torch.stack([s.mean() for s in ce.split([len(x[2]) for x in texts])]).mean()

    def examples(self,kind,rows):
        q = [e.get('image_path',e.get('image')) for e in rows]
        r = [] if kind=='domain' else [e.get('normal_image_path',e.get('template_image')) for e in rows]
        images,outputs = self.visual(q,r)
        texts = [self.text(images.size(1),*task(kind,e)) for e in rows]
        losses = dict(sft=self.language(images,outputs[-1] if outputs else None,texts))
        if outputs:
            pred,_,logits,_ = outputs
            mask = torch.from_numpy(np.stack([mask_grid(e['mask_path']) for e in rows])).cuda()
            losses['loc'] = localization(logits,mask)
            error = 1-F.cosine_similarity(pred,images[:,0].float(),dim=-1)
            losses['pred'] = ((error*(1-mask)).sum(1)/(1-mask).sum(1).clamp_min(1)).mean()
        return losses

    def pairs(self,triples):
        swap = self.stage.ablation=='exchange'
        images,out = self.visual([p for a,b,c in triples for p in (a,b)],
                                 [c for a,b,c in triples for _ in range(2)])
        ev = out[-1] if out is not None else None
        if swap:
            images = torch.cat([images,images])
            ev = torch.cat([ev,ev.unflatten(0,(-1,2)).flip(1).flatten(0,1)])
        logits = self.language(images,ev,[self.text(2,PAIR,None)]*len(images))
        s = (logits[:,self.stage.letters['Yes']]-logits[:,self.stage.letters['No']]).view(-1,len(triples),2)
        full = s[0]
        losses = dict(binary=F.binary_cross_entropy_with_logits(full,full.new_tensor([0.,1.]).expand_as(full)),
                      pair=self.pair_weight*F.relu(1-full[:,1]+full[:,0]).mean())
        if swap:
            from .heads import exchange_loss
            losses['exchange'] = .2*exchange_loss(full,s[1])
        return losses
