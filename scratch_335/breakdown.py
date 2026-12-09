import sys, time, json
import torch, torch.distributed as dist
from torchmetrics.retrieval import RetrievalMAP

sys.path.insert(0, "/srv/fb2/morning2011/0335-torchmetrics-1-499a8c30/scratch_335")
from data335 import gen_shard

dist.init_process_group("gloo")
rank = dist.get_rank(); ws = dist.get_world_size()
layout = sys.argv[1] if len(sys.argv) > 1 else "unique"
n_upd = int(sys.argv[2]) if len(sys.argv) > 2 else 1000
recs = int(sys.argv[3]) if len(sys.argv) > 3 else 16

metric = RetrievalMAP(empty_target_action="neg")
batches = gen_shard(seed=100+rank, n_updates=n_upd, recs=recs, layout=layout, rank=rank, ws=ws)
for idx, p, t in batches:
    metric.update(p, t, idx)
dist.barrier()

# time sync alone (the mechanism under fix)
t = time.perf_counter()
metric._sync_dist()
t_sync = time.perf_counter() - t

# time the metric body on the already-synced global state (unwrapped compute)
t = time.perf_counter()
v = RetrievalMAP.compute(metric)
t_body = time.perf_counter() - t
print(json.dumps({"rank": rank, "layout": layout, "sync_s": round(t_sync, 4),
                  "compute_body_s": round(t_body, 4), "total_s": round(t_sync+t_body, 4),
                  "value": float(v)}), flush=True)
dist.destroy_process_group()
