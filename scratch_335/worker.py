import os, sys, time, json
import torch
import torch.distributed as dist
from torchmetrics.retrieval import RetrievalMAP, RetrievalMRR, RetrievalPrecision

def make_data(seed, n_updates, recs_per_update, varying_len=False):
    """Deterministic per-rank data; returns list of (indexes, preds, target) batches."""
    g = torch.Generator().manual_seed(seed)
    batches = []
    for u in range(n_updates):
        n = recs_per_update
        if varying_len:
            n = max(1, int(torch.randint(1, recs_per_update + 1, (1,), generator=g).item()))
        # query ids: each update uses a block of query ids unique per (rank, update)
        base = seed * 10_000_000 + u * (recs_per_update + 2)
        indexes = torch.arange(base, base + n, dtype=torch.long)
        preds = torch.rand(n, generator=g, dtype=torch.float64)
        target = (torch.rand(n, generator=g) > 0.5).long()
        # ensure at least one positive per some queries? keep random; empty_target_action default neg
        batches.append((indexes, preds, target))
    return batches

def run(scenario):
    rank = dist.get_rank(); ws = dist.get_world_size()
    torch.manual_seed(1234 + rank)
    metric = RetrievalMAP(empty_target_action="neg")

    if scenario == "equal_small":
        n_upd = 5; recs = 4
        updates = n_upd
    elif scenario == "unequal":
        # rank 0: 3 updates, rank 1: 1 update (and maybe rank2 zero)
        updates = {0: 3, 1: 1, 2: 0, 3: 2}.get(rank, 2) if ws >= 3 else {0: 3, 1: 1}[rank]
        recs = 5
    elif scenario == "zero_rank":
        updates = 0 if rank == 0 else 4
        recs = 6
    elif scenario == "perf":
        updates = 1000
        recs = 16
    elif scenario == "varylen":
        updates = 20
        recs = 16
    else:
        raise ValueError(scenario)

    seed_base = 100 + rank
    batches = make_data(seed_base, updates, recs, varying_len=(scenario == "varylen"))
    t0 = time.perf_counter()
    for idx, preds, target in batches:
        metric.update(preds, target, idx)
    t_update = time.perf_counter() - t0

    dist.barrier()
    t1 = time.perf_counter()
    val = metric.compute()
    t_compute = time.perf_counter() - t1
    val_f = float(val.detach().cpu())
    print(json.dumps({"rank": rank, "ws": ws, "scenario": scenario,
                      "updates": updates, "value": val_f,
                      "update_s": round(t_update, 4),
                      "sync_compute_s": round(t_compute, 4)}), flush=True)
    dist.barrier()

if __name__ == "__main__":
    dist.init_process_group("gloo")
    scenario = sys.argv[1] if len(sys.argv) > 1 else "equal_small"
    try:
        run(scenario)
    finally:
        dist.destroy_process_group()
