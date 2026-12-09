import os, sys, torch, torch.distributed as dist
sys.path.insert(0, "/srv/fb2/shared/py3.12/torch-2.12.1")
from torchmetrics.utilities.distributed import gather_all_tensors

dist.init_process_group("gloo")
rank = dist.get_rank(); ws = dist.get_world_size()
mode = sys.argv[1]
if mode == "mixed":
    # rank0 empty float32 placeholder (like _sync_dist cat empty branch); rank1 int64 data
    x = torch.tensor([], dtype=torch.float32) if rank == 0 else torch.arange(5, dtype=torch.int64)
elif mode == "mixed2":
    # both non-empty but different dtypes
    x = torch.arange(3, dtype=torch.float32) if rank == 0 else torch.arange(5, dtype=torch.int64)
elif mode == "same_int_empty":
    # all ranks use int64; empty rank uses int64 empty
    x = torch.tensor([], dtype=torch.int64) if rank == 0 else torch.arange(5, dtype=torch.int64)
print(f"rank{rank} start dtype={x.dtype} shape={tuple(x.shape)}", flush=True)
try:
    out = gather_all_tensors(x)
    for i, t in enumerate(out):
        print(f"rank{rank} got slot{i}: dtype={t.dtype} shape={tuple(t.shape)} val={t.tolist()}", flush=True)
    try:
        c = torch.cat(out, dim=0)
        print(f"rank{rank} CAT OK dtype={c.dtype} val={c.tolist()}", flush=True)
    except Exception as e:
        print(f"rank{rank} CAT FAIL: {type(e).__name__}: {e}", flush=True)
except Exception as e:
    print(f"rank{rank} GATHER FAIL: {type(e).__name__}: {e}", flush=True)
dist.destroy_process_group()
