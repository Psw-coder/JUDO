import torch
import torch.nn.functional as F
from peft import LoraConfig, get_peft_model
from transformers import AutoProcessor, Qwen2_5_VLForConditionalGeneration

from .data import GRID, intervention, picture, target
from .heads import exchange_loss, Normality, localization, synthetic_losses, views

PAIR = 'Is there a defect in the first image? Answer Yes or No.'


class Stage:
    def __init__(self, model_path, variant, topk, ablation="none", backend="sdpa"):
        self.variant = variant
        self.ablation = ablation
        self.processor = AutoProcessor.from_pretrained(model_path, local_files_only=True, use_fast=False)
        self.tok = self.processor.tokenizer
        self.base = Qwen2_5_VLForConditionalGeneration.from_pretrained(
            model_path, local_files_only=True, torch_dtype=torch.bfloat16,
            device_map={'': 0}, attn_implementation=backend)
        self.base.config.use_cache = False
        cfg = LoraConfig(r=32, lora_alpha=64, lora_dropout=0.,
                         target_modules=r'model\.layers\.\d+\.self_attn\.(q|k|v|o)_proj')
        self.adapter = get_peft_model(self.base, cfg)
        self.adapter.print_trainable_parameters()
        self.base.visual.requires_grad_(False).eval()
        self.net = Normality(topk=topk, direct=ablation=="direct",
                             spatial=ablation=="spatial").cuda() if variant != 'C' else None
        self.letters = {}
        for s in ['Yes', 'No', 'A', 'B', 'C', 'D']:
            ids = self.tok.encode(s, add_special_tokens=False)
            assert len(ids) == 1
            self.letters[s] = ids[0]

    @torch.no_grad()
    def encode(self, images):
        p = self.processor.image_processor(images=images, return_tensors='pt', do_resize=False)
        grid = p.image_grid_thw.cuda()
        assert (grid == grid.new_tensor([1, GRID*2, GRID*2])).all()
        return self.base.visual(p.pixel_values.cuda().bfloat16(), grid_thw=grid).reshape(len(images), GRID**2, -1)

    def visual(self, queries, ref):
        imgs = queries + [ref]
        if self.net is not None and not self.net.direct:
            imgs += [view for q in queries for view in views(q)]
        z = self.encode(imgs)
        n = len(queries)
        obs, refs = z[:n], z[n:n+1].expand(n, -1, -1)
        outputs = None
        if self.net is not None:
            masked = None if self.net.direct else z[n+1:].reshape(n, 4, GRID**2, -1)
            outputs = self.net(obs, masked, refs)
        return obs, refs, outputs

    def language(self, images, evidence, question, answer=None):
        """Teacher force only the answer, or return the first unconstrained logits."""
        content = [{'type': 'image'} for _ in images]
        intro = 'First image is the query. Second image is the normal reference.\n' if len(images)==2 else ''
        content.append({'type': 'text', 'text': intro + question})
        prompt = self.processor.apply_chat_template([dict(role='user', content=content)],
                                                    tokenize=False, add_generation_prompt=True)
        prompt = prompt.replace('<|image_pad|>', '<|image_pad|>'*(GRID**2))
        prefix = self.tok.encode(prompt, add_special_tokens=False)
        # Reserve regular positions after the last image, before the question.
        end = len(prefix) - prefix[::-1].index(self.base.config.vision_end_token_id)
        if evidence is not None:
            prefix[end:end] = [self.letters['A']]*len(evidence)
        labels = self.tok.encode(answer, add_special_tokens=False)+[self.tok.eos_token_id] if answer else []
        ids = torch.tensor([prefix + labels[:-1]], device='cuda')
        grid = ids.new_tensor([[1, GRID*2, GRID*2]]*len(images))
        pos, _ = self.base.get_rope_index(ids, image_grid_thw=grid)
        embeds = self.base.get_input_embeddings()(ids)
        embeds[ids == self.base.config.image_token_id] = torch.cat(images).to(embeds)
        if evidence is not None:
            embeds[0, end:end+len(evidence)] = (.1*evidence).to(embeds)
        hidden = self.base.model(inputs_embeds=embeds, position_ids=pos, use_cache=False).last_hidden_state
        logits = self.base.lm_head(hidden[0, len(prefix)-1:]).float()
        if labels:
            return F.cross_entropy(logits, ids.new_tensor(labels))
        return logits[0]

    def pair_logits(self, obs, refs, tokens, swap=False):
        scores = []
        for i in range(2):
            ev = None if tokens is None else tokens[1-i if swap else i]
            out = self.language([obs[i], refs[i]], ev, PAIR)
            scores.append(out[self.letters['Yes']]-out[self.letters['No']])
        return torch.stack(scores)

    def synthetic(self, group, rng, evaluate=False, triple=None):
        q, r = rng.sample(group, 2)
        images, mask = intervention(picture(q), rng, hard=self.ablation in ("hard", "no_pair", "mixed", "exchange") and not evaluate)
        obs, refs, outputs = self.visual(images, picture(r))
        tokens = outputs[-1] if outputs else None
        if evaluate:
            s = self.pair_logits(obs, refs, tokens)
            metrics = {'pair_correct': float((s[0]<0) & (s[1]>0)), 'pair_gap': float(s[1]-s[0])}
            if tokens is not None:
                swapped = self.pair_logits(obs, refs, tokens, swap=True)
                metrics['swapped_gap'] = float(swapped[1]-swapped[0])
            return metrics
        mask = torch.as_tensor(mask, device='cuda')
        if self.ablation in ("direct", "no_reg"):
            return dict(loc=localization(outputs[2], torch.stack([mask*0, mask]*2)))
        losses = synthetic_losses(obs, *outputs[:3], mask)
        if self.variant == 'D':
            losses.pop('inv')
        if self.variant == 'F':
            if triple is not None:
                normal, bad, ref = triple
                obs, refs, paired = self.visual([picture(normal), picture(bad)], picture(ref))
                tokens = paired[-1]
            s = self.pair_logits(obs, refs, tokens)
            losses['sft'] = F.binary_cross_entropy_with_logits(s, s.new_tensor([0., 1.]))
            losses['pair'] = F.relu(1 - s[1] + s[0])
            if self.ablation == "exchange":
                swapped = self.pair_logits(obs, refs, tokens, swap=True)
                losses['exchange'] = exchange_loss(s, swapped)
        return losses

    def example(self, kind, e, evaluate=False):
        if kind == 'domain':
            z = self.encode([picture(e['image'])])
            return dict(sft=self.language([z[0]], None, e['problem'], e['solution']))
        if kind == 'real':
            q, r = e['image_path'], e['normal_image_path']
            prompt = 'Compare the two images and describe any defect in the first image.'
            answer = e['gt'] or 'There is no defect in the first image.'
        else:
            q, r = e['image'], e['template_image']
            prompt = e['problem'] + '\nRespond with the option letter first, then explain.'
            answer = e['solution'] + '\n' + e['domain_gt']
        obs, refs, outputs = self.visual([picture(q)], picture(r))
        images = [obs[0], refs[0]]
        tokens = outputs[-1][0] if outputs else None
        if evaluate:
            import ast
            opts = list(ast.literal_eval(e['problem'][e['problem'].index('{'):]))
            def choice(ev):
                out = self.language(images, ev, prompt)
                return opts[out[[self.letters[o] for o in opts]].argmax().item()]
            pred = choice(tokens)
            row = dict(id=e['id'], kind=e['type'], gold=e['solution'], pred=pred)
            if outputs:
                row.update(removed=choice(None), scores=outputs[2][0].tolist(), mask=target(e['mask_path']).tolist())
            return row
        loss = dict(sft=self.language(images, tokens, prompt, answer))
        if outputs:
            labels = torch.as_tensor(target(e['mask_path']), device='cuda')
            loss['loc'] = localization(outputs[2][0], labels)
        return loss
