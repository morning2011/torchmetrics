import time, sys
import torch
from torchmetrics.retrieval import RetrievalMAP, RetrievalMRR

def make(seed, n_updates, recs, mode):
    g = torch.Generator().manual_seed(seed)
    out=[]
    for u in range(n_updates):
        n=recs
        if mode=="unique":
            base = seed*10_000_000 + u*(recs+2)
            idx = torch.arange(base, base+n, dtype=torch.long)
        elif mode=="reuse16":
            idx = torch.arange(n, dtype=torch.long)
        elif mode=="rand10":
            idx = torch.randint(0,10,(n,),generator=g)
        preds = torch.rand(n, generator=g, dtype=torch.float64)
        target = (torch.rand(n, generator=g)>0.5).long()
        out.append((idx,preds,target))
    return out

mode = sys.argv[1] if len(sys.argv)>1 else "unique"
metric = RetrievalMAP(empty_target_action="neg")
batches = make(100, 1000, 16, mode)
t0=time.perf_counter()
for idx,p,t in batches: metric.update(p,t,idx)
t_upd=time.perf_counter()-t0
# warmup compute once? time it
t1=time.perf_counter(); v=metric.compute(); t_c=time.perf_counter()-t1
print(f"mode={mode} update={t_upd:.3f} compute={t_c:.3f} value={float(v):.6f}")
