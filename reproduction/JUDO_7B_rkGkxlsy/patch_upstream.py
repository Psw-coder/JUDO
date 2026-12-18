from pathlib import Path
import sys

base=Path("code/open-r1-multimodal/src/open_r1")
def edit(path, changes):
    s=path.read_text()
    for old,new in changes:
        if s.count(old) != 1:
            raise RuntimeError((str(path),old[:110],s.count(old)))
        s=s.replace(old,new)
    compile(s,str(path),"exec")
    path.write_text(s)

edit(base/"trainer/__init__.py",[
    ("from .grpo_trainer import Qwen2VLGRPOTrainer\n",""),
    ('"Qwen2VLGRPOTrainer",',""),
])
edit(base/"grpo_seg_twoimg.py",[
    ('_semantic_model = SentenceTransformer(', 'torch.cuda.set_device(int(os.environ.get("LOCAL_RANK", "0")))\n_semantic_model = SentenceTransformer('),
    ('    trainer.train()\n    trainer.save_model(training_args.output_dir)', '''    from transformers.trainer_utils import get_last_checkpoint
    checkpoint = get_last_checkpoint(training_args.output_dir) if os.path.isdir(training_args.output_dir) else None
    trainer.train(resume_from_checkpoint=training_args.resume_from_checkpoint or checkpoint)
    trainer.save_state()
    trainer.save_model(training_args.output_dir)'''),
])
edit(base/"trainer/grpo_trainer_diff.py",[
    ("temperature=args.temperature\n","temperature=args.temperature,\n"),
    ("return self.num_samples * self.mini_repeat_count * self.repeat_count",
     "return (self.num_samples // self.batch_size * self.batch_size) * self.mini_repeat_count * self.repeat_count"),
    ("def _get_per_token_logps(self, model, input_ids, attention_mask, pixel_values, image_grid_thw):",
     "def _get_per_token_logps(self, model, input_ids, attention_mask, pixel_values, image_grid_thw, start):"),
    ("logits = logits[:, :-1, :]", "logits = logits[:, start:-1, :]"),
    ("input_ids = input_ids[:, 1:]", "input_ids = input_ids[:, start + 1:]"),
    ('''        if self.max_prompt_length is not None:
            prompt_ids = prompt_ids[:, -self.max_prompt_length :]
            prompt_mask = prompt_mask[:, -self.max_prompt_length :]''',
     '''        if self.max_prompt_length is not None and prompt_ids.size(1) > self.max_prompt_length:
            if not getattr(self, "_reported_long_prompt", False):
                print(f"Preserving full {prompt_ids.size(1)}-token multimodal prompt "
                      f"to retain its image tokens (configured {self.max_prompt_length}).", flush=True)
                self._reported_long_prompt = True'''),
    ('''            prompt_completion_ids = unwrapped_model.generate(**prompt_inputs, generation_config=self.generation_config)''',
     '''            was_training = unwrapped_model.training
            unwrapped_model.eval()
            try:
                prompt_completion_ids = unwrapped_model.generate(
                    **prompt_inputs, generation_config=self.generation_config, use_cache=True
                )
            finally:
                unwrapped_model.train(was_training)'''),
    ('''        pixel_values = prompt_inputs["pixel_values"].repeat(self.num_generations, 1)
        image_grid_thw = prompt_inputs["image_grid_thw"].repeat_interleave(self.num_generations, dim=0)''',
     '''        # Generated rows are grouped by prompt, so repeat each prompt's complete image pair.
        image_counts = [len(sample_images) for sample_images in images]
        grid_groups = list(image_grid_thw.split(image_counts))
        patch_counts = [int(group.prod(dim=1).sum()) for group in grid_groups]
        pixel_groups = list(pixel_values.split(patch_counts))
        pixel_values = torch.cat([group.repeat(self.num_generations, 1) for group in pixel_groups], dim=0)
        image_grid_thw = torch.cat([group.repeat(self.num_generations, 1) for group in grid_groups], dim=0)'''),
    ('''                    model, prompt_completion_ids, attention_mask, pixel_values, image_grid_thw
                )
                old_per_token_logps = old_per_token_logps[:, prompt_length - 1:]''',
     '''                    model, prompt_completion_ids, attention_mask, pixel_values, image_grid_thw, prompt_length - 1
                )'''),
    ('''                    self.ref_model, prompt_completion_ids, attention_mask, pixel_values, image_grid_thw
                )''',
     '''                    self.ref_model, prompt_completion_ids, attention_mask, pixel_values, image_grid_thw, prompt_length - 1
                )'''),
    ('''                        model, prompt_completion_ids, attention_mask, pixel_values, image_grid_thw
                    )''',
     '''                        model, prompt_completion_ids, attention_mask, pixel_values, image_grid_thw, prompt_length - 1
                    )'''),
    ('''        if ref_per_token_logps is not None:
            ref_per_token_logps = ref_per_token_logps[:, prompt_length - 1:]

''',""),
    ('''        per_token_logps = self._get_per_token_logps(model, input_ids, attention_mask, pixel_values, image_grid_thw)
        # Get rid of the prompt (-1 because of the shift done in get_per_token_logps)
        per_token_logps = per_token_logps[:, prompt_ids.size(1) - 1:]''',
     '''        per_token_logps = self._get_per_token_logps(
            model, input_ids, attention_mask, pixel_values, image_grid_thw, prompt_ids.size(1) - 1
        )''')
])

