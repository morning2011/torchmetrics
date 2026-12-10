"""2-rank gloo DDP smoke test for task-355 streaming states.

Each rank updates a disjoint shard of the same deterministic dataset and calls
``metric.compute()`` (which auto-syncs the registered sum/max states). The result
must equal a single-process metric updated with the full dataset.
"""
import os
import sys

import torch
import torch.distributed as dist
import torch.multiprocessing as mp

sys.path.insert(0, "/srv/fb2/morning2011/0355-torchmetrics-3-8f0ec43c/src")


def get_free_port():
    import socket
    s = socket.socket()
    s.bind(("127.0.0.1", 0))
    port = s.getsockname()[1]
    s.close()
    return port


def worker(rank, world_size, port):
    os.environ["MASTER_ADDR"] = "127.0.0.1"
    os.environ["MASTER_PORT"] = str(port)
    dist.init_process_group("gloo", rank=rank, world_size=world_size)

    from torchmetrics.classification import (
        BinaryAccuracy,
        BinaryAUROC,
        BinaryAveragePrecision,
        BinaryPrecisionRecallCurve,
    )

    g = torch.Generator().manual_seed(355)
    n = 20_000
    logits = torch.randn(n, generator=g) * 3.0
    target = (torch.rand(n, generator=g) < torch.sigmoid(logits)).long()

    shard = slice(rank * (n // world_size), (rank + 1) * (n // world_size))
    l_shard, y_shard = logits[shard], target[shard]

    failures = []

    def check(name, got, ref, tol=1e-6):
        ok = torch.allclose(got.double(), ref.double(), atol=tol)
        print(f"rank{rank} {name}: got={float(got):.8f} ref={float(ref):.8f} {'OK' if ok else 'MISMATCH'}")
        if not ok:
            failures.append(name)

    # exact-path AUROC / AP / Accuracy: sharded updates + DDP sync vs full single process
    for Cls, name in [(BinaryAUROC, "auroc"), (BinaryAveragePrecision, "ap"), (BinaryAccuracy, "acc")]:
        ddp_m = Cls()
        # split each shard into a couple of update chunks
        for i in range(0, l_shard.numel(), 4096):
            ddp_m.update(l_shard[i : i + 4096], y_shard[i : i + 4096])
        got = ddp_m.compute()

        ref_m = Cls()
        ref_m.update(logits, target)
        ref = ref_m.compute()
        check(f"ddp exact {name}", got, ref, tol=1e-7)

    # binned PRC with the dual-grid O(T) states: the compute output is produced inside the
    # sync context from the cross-rank reduced states; compare the curve to a full-process run.
    T = 200
    thr = torch.linspace(0, 1, T)
    ddp_b = BinaryPrecisionRecallCurve(thresholds=thr)
    for i in range(0, l_shard.numel(), 4096):
        ddp_b.update(l_shard[i : i + 4096], y_shard[i : i + 4096])
    p_ddp, r_ddp, _ = ddp_b.compute()

    ref_b = BinaryPrecisionRecallCurve(thresholds=thr)
    ref_b.update(logits, target)
    p_ref, r_ref, _ = ref_b.compute()
    nan_ok = torch.equal(torch.isnan(p_ddp), torch.isnan(p_ref)) and torch.allclose(
        p_ddp[~torch.isnan(p_ddp)], p_ref[~torch.isnan(p_ref)], atol=1e-12
    ) and torch.allclose(r_ddp, r_ref, atol=1e-12)
    print(f"rank{rank} ddp binned PRC curve equal to full (nan-aware): {nan_ok}")
    if not nan_ok:
        failures.append("binned-prc-curve")

    # Binned AUROC scalar exercises the same resolved confmat through AUROC's compute.
    ddp_ba = BinaryAUROC(thresholds=thr)
    for i in range(0, l_shard.numel(), 4096):
        ddp_ba.update(l_shard[i : i + 4096], y_shard[i : i + 4096])
    got_ba = ddp_ba.compute()
    ref_ba = BinaryAUROC(thresholds=thr)
    ref_ba.update(logits, target)
    ref_ba_val = ref_ba.compute()
    check(f"ddp binned auroc rank{rank}", got_ba, ref_ba_val, tol=1e-10)

    dist.destroy_process_group()
    if failures:
        print(f"RANK {rank} FAILURES: {failures}")
        sys.exit(2)
    print(f"RANK {rank} ALL DDP CHECKS PASSED")


if __name__ == "__main__":
    port = get_free_port()
    ctx = mp.get_context("spawn")
    procs = []
    for rank in range(2):
        p = ctx.Process(target=worker, args=(rank, 2, port))
        p.start()
        procs.append(p)
    code = 0
    for p in procs:
        p.join(timeout=300)
        if p.exitcode != 0:
            code = 1
            print(f"worker exit code {p.exitcode}")
    sys.exit(code)
