"""Distributed worker for task 335 verification. Launched via torchrun.

Args (JSON on argv[1]): metric, ws(ignored, from env), scenario, layout, n_upd, recs,
vary_len, out_path.
Prints one JSON line per rank with value(s), timing and update counts; rank 0 writes the
serialized global result to out_path.
"""
import json
import sys
import time

import torch
import torch.distributed as dist

sys.path.insert(0, "/srv/fb2/morning2011/0335-torchmetrics-1-499a8c30/scratch_335")
from data335 import gen_shard, rank_update_counts, serialize  # noqa: E402

from torchmetrics.retrieval import (  # noqa: E402
    RetrievalFallOut,
    RetrievalHitRate,
    RetrievalMAP,
    RetrievalMRR,
    RetrievalNormalizedDCG,
    RetrievalPrecision,
    RetrievalPrecisionRecallCurve,
    RetrievalRPrecision,
    RetrievalRecall,
)

METRICS = {
    "MAP": RetrievalMAP,
    "MRR": RetrievalMRR,
    "Precision": RetrievalPrecision,
    "Recall": RetrievalRecall,
    "HitRate": RetrievalHitRate,
    "NDCG": RetrievalNormalizedDCG,
    "RPrecision": RetrievalRPrecision,
    "FallOut": RetrievalFallOut,
    "PRCurve": RetrievalPrecisionRecallCurve,
}


def main() -> None:
    spec = json.loads(sys.argv[1])
    dist.init_process_group("gloo")
    rank = dist.get_rank()
    ws = dist.get_world_size()

    metric_cls = METRICS[spec["metric"]]
    metric = metric_cls(empty_target_action="neg") if spec["metric"] != "FallOut" else metric_cls()

    counts = [rank_update_counts(spec["scenario"], r, ws, spec["n_upd"]) for r in range(ws)]
    my_count = counts[rank]
    # this rank feeds exactly its own deterministic shard; the canonical single-process
    # reference concatenates the same shards in rank order
    shard = gen_shard(100 + rank, my_count, spec["recs"], spec["layout"], rank=rank, ws=ws,
                      vary_len=spec.get("vary_len", False))
    for idx, preds, target in shard:
        metric.update(preds, target, idx)

    dist.barrier()
    t0 = time.perf_counter()
    value = metric.compute()
    elapsed = time.perf_counter() - t0

    payload = {"rank": rank, "ws": ws, "count": my_count, "elapsed_s": elapsed, "value": serialize(value)}
    print("DIST_RESULT " + json.dumps(payload), flush=True)

    # every rank writes its own result file (torchrun can interleave worker stdout)
    with open(spec["out_path"] + f".rank{rank}", "w") as fh:
        json.dump(payload, fh)

    if rank == 0:
        with open(spec["out_path"], "w") as fh:
            json.dump({"value": serialize(value), "elapsed_s": elapsed, "counts": counts}, fh)

    dist.barrier()
    dist.destroy_process_group()


if __name__ == "__main__":
    main()
