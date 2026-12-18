import datetime
import os
import torch
import torch.distributed as dist
rank = int(os.environ["LOCAL_RANK"])
torch.cuda.set_device(rank)
print(f"rank={rank}, torch={torch.__version__}, nccl={torch.cuda.nccl.version()}", flush=True)
dist.init_process_group("nccl", timeout=datetime.timedelta(seconds=20))
x=torch.tensor([dist.get_rank()+1.0], device=rank)
dist.all_reduce(x)
torch.cuda.synchronize()
assert x.item() == dist.get_world_size()*(dist.get_world_size()+1)/2
print(f"all_reduce rank={rank} value={x.item()}", flush=True)
dist.destroy_process_group()
