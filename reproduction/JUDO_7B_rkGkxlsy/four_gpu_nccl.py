from ctypes import CDLL, byref, c_int
from datetime import timedelta
import os
import torch
import torch.distributed as dist
rank = int(os.environ["LOCAL_RANK"])
torch.cuda.set_device(rank)
v=c_int()
assert CDLL("libnccl.so.2").ncclGetVersion(byref(v)) == 0
assert v.value == 22707
dist.init_process_group("nccl", timeout=timedelta(seconds=35))
x = torch.full((1024 * 256,), rank+1, device="cuda", dtype=torch.float32)
dist.all_reduce(x)
assert (x==10).all().item()
print(f"rank {rank} / 4: 1-MiB NCCL all_reduce OK (runtime {v.value})",flush=True)
dist.destroy_process_group()
