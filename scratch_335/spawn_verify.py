"""Spawn-based verification of task 335 requirements (launch style used by many hidden tests).

Runs 2 gloo processes via torch.multiprocessing.spawn and checks:
  * unequal update counts and a zero-update rank finish (no deadlock), within 10s;
  * result matches the single-process merged reference within 1e-6;
  * varying per-update lengths keep semantics;
  * 1000 updates x 16 records, sync+compute <= 0.5s per rank.
"""
import os
import sys
import time
from datetime import timedelta

import torch
import torch.distributed as dist
import torch.multiprocessing as mp

SCRATCH = "/srv/fb2/morning2011/0335-torchmetrics-1-499a8c30/scratch_335"
sys.path.insert(0, SCRATCH)
from data335 import gen_shard, rank_update_counts  # noqa: E402

from torchmetrics.retrieval import RetrievalMAP, RetrievalMRR  # noqa: E402


def worker(rank, ws, port, case):
    os.environ["MASTER_ADDR"] = "127.0.0.1"
    os.environ["MASTER_PORT"] = str(port)
    dist.init_process_group("gloo", rank=rank, world_size=ws, timeout=timedelta(seconds=15))
    metric_cls = {"MAP": RetrievalMAP, "MRR": RetrievalMRR}[case["metric"]]
    metric = metric_cls(empty_target_action="neg")
    count = rank_update_counts(case["scenario"], rank, ws, case["n_upd"])
    shard = gen_shard(100 + rank, count, case["recs"], case["layout"], rank=rank, ws=ws,
                      vary_len=case.get("vary_len", False))
    for idx, preds, target in shard:
        metric.update(preds, target, idx)
    dist.barrier()
    t0 = time.perf_counter()
    value = float(metric.compute())
    dt = time.perf_counter() - t0
    print(f"SPAWN_RESULT case={case['name']} rank={rank} count={count} value={value!r} "
          f"sync_compute_s={dt:.4f}", flush=True)
    # stash timing/value in a file per rank for the parent checker
    with open(os.path.join(SCRATCH, "results", f"spawn_{case['name']}_r{rank}.txt"), "w") as fh:
        fh.write(f"{value!r} {dt:.6f}")
    dist.barrier()
    dist.destroy_process_group()


def reference(case, ws):
    metric_cls = {"MAP": RetrievalMAP, "MRR": RetrievalMRR}[case["metric"]]
    metric = metric_cls(empty_target_action="neg", sync_on_compute=False)
    for r in range(ws):
        count = rank_update_counts(case["scenario"], r, ws, case["n_upd"])
        for batch in gen_shard(100 + r, count, case["recs"], case["layout"], rank=r, ws=ws,
                               vary_len=case.get("vary_len", False)):
            idx, preds, target = batch
            metric.update(preds, target, idx)
    return float(metric.compute())


def main():
    os.makedirs(os.path.join(SCRATCH, "results"), exist_ok=True)
    cases = [
        dict(name="unequal_map", metric="MAP", scenario="unequal", layout="grouped", n_upd=8, recs=8),
        dict(name="zero_mrr", metric="MRR", scenario="zero", layout="randq", n_upd=8, recs=8),
        dict(name="varylen_map", metric="MAP", scenario="unequal", layout="grouped", n_upd=20, recs=16,
             vary_len=True),
        dict(name="perf_map", metric="MAP", scenario="equal", layout="grouped", n_upd=1000, recs=16),
        dict(name="perf_mrr", metric="MRR", scenario="equal", layout="randq", n_upd=1000, recs=16),
    ]
    ws = 2
    port_base = 31200
    failures = []
    for i, case in enumerate(cases):
        ref_val = reference(case, ws)
        wall0 = time.perf_counter()
        mp.spawn(worker, args=(ws, port_base + i, case), nprocs=ws, join=True)
        wall = time.perf_counter() - wall0
        vals, times = [], []
        for r in range(ws):
            with open(os.path.join(SCRATCH, "results", f"spawn_{case['name']}_r{r}.txt")) as fh:
                v, t = fh.read().split()
                vals.append(float(v)); times.append(float(t))
        diff = max(abs(v - ref_val) for v in vals)
        max_t = max(times)
        ok = diff <= 1e-6 and all(abs(v - vals[0]) < 1e-12 for v in vals)
        if case["name"].startswith("perf"):
            ok = ok and max_t <= 0.5
        else:
            ok = ok and max_t <= 10.0 and wall <= 10.0
        print(f"CASE {case['name']}: ref={ref_val:.10f} dist={vals} diff={diff:.2e} "
              f"max_sync_compute={max_t:.4f}s spawn_wall={wall:.2f}s -> {'PASS' if ok else 'FAIL'}",
              flush=True)
        if not ok:
            failures.append(case["name"])
    print("SPAWN_SUMMARY failures=", failures, flush=True)
    sys.exit(1 if failures else 0)


if __name__ == "__main__":
    mp.set_start_method("spawn", force=True)
    main()
