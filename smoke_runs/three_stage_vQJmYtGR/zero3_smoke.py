import os

import deepspeed
import torch
import torch.distributed as dist

local_rank = int(os.environ["LOCAL_RANK"])
torch.cuda.set_device(local_rank)
dist.init_process_group("nccl")
model = torch.nn.Linear(8, 2)
optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3)
engine, _, _, _ = deepspeed.initialize(
    model=model,
    optimizer=optimizer,
    config={
        "train_micro_batch_size_per_gpu": 1,
        "zero_optimization": {"stage": 3},
        "zero_allow_untested_optimizer": True,
    },
)
loss = engine(torch.ones((1, 8), device=engine.device)).square().mean()
assert torch.isfinite(loss).item()
engine.backward(loss)
engine.step()
assert engine.global_steps == 1
print("DeepSpeed ZeRO-3 single-GPU optimizer step OK")
dist.destroy_process_group()
