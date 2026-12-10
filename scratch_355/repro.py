"""Reproduce task 355: logits streaming chunk-invariance / dtype consistency.

Runs the same fixed logits+targets through torchmetrics metrics fed in
different chunkings and dtypes, comparing against a float64 reference.
"""
import sys
import time

import torch

sys.path.insert(0, "/srv/fb2/morning2011/0355-torchmetrics-3-8f0ec43c/src")

from torchmetrics.classification import (  # noqa: E402
    BinaryAccuracy,
    BinaryAUROC,
    BinaryAveragePrecision,
)


def make_data(n=200_000, seed=1234, scale=12.0, dtype=torch.float64):
    g = torch.Generator().manual_seed(seed)
    # Strongly separated-but-noisy logits with wide magnitude range so that
    # score-sorted chunks contain batches whose values all land in [0, 1].
    logits = torch.randn(n, generator=g, dtype=torch.float64) * scale
    # Correlate labels with logits so metrics are nontrivial.
    probs = torch.sigmoid(logits)
    target = (torch.rand(n, generator=g, dtype=torch.float64) < probs).to(torch.long)
    return logits.to(dtype), target


def feed(metric, logits, target, mode, chunk=4096):
    """Feed data in a given chunking mode."""
    n = logits.numel()
    if mode == "whole":
        metric.update(logits, target)
    elif mode == "one":
        for i in range(n):
            metric.update(logits[i:i + 1], target[i:i + 1])
    elif mode == "chunks":
        for i in range(0, n, chunk):
            metric.update(logits[i:i + chunk], target[i:i + chunk])
    elif mode == "score_chunks":
        # sort by score descending, then split into equal chunks
        order = torch.argsort(logits, descending=True)
        ls, ts = logits[order], target[order]
        for i in range(0, n, chunk):
            metric.update(ls[i:i + chunk], ts[i:i + chunk])
    elif mode == "random_chunks":
        g = torch.Generator().manual_seed(99)
        perm = torch.randperm(n, generator=g)
        ls, ts = logits[perm], target[perm]
        for i in range(0, n, chunk):
            metric.update(ls[i:i + chunk], ts[i:i + chunk])
    else:
        raise ValueError(mode)
    return metric.compute()


def ref_metrics(logits64, target):
    from sklearn.metrics import accuracy_score, average_precision_score, roc_auc_score

    p = torch.sigmoid(logits64).numpy()
    y = target.numpy()
    return {
        "auroc": torch.tensor(roc_auc_score(y, p), dtype=torch.float64),
        "ap": torch.tensor(average_precision_score(y, p), dtype=torch.float64),
        "acc": torch.tensor(accuracy_score(y, (p > 0.5).astype(int)), dtype=torch.float64),
    }


def main():
    n = int(sys.argv[1]) if len(sys.argv) > 1 else 20_000
    print(f"=== N={n} ===")
    logits64, target = make_data(n=n)
    ref = ref_metrics(logits64, target)
    print("float64 sklearn ref:", {k: round(float(v), 8) for k, v in ref.items()})

    dtypes = {
        "fp32": torch.float32,
        "bf16": torch.bfloat16,
        "fp16": torch.float16,
    }
    modes = ["whole", "chunks", "one", "score_chunks", "random_chunks"]

    for dname, dt in dtypes.items():
        logits = logits64.to(dt)
        print(f"\n--- dtype {dname} ---")
        for mname, Cls in [("AUROC", BinaryAUROC), ("AP", BinaryAveragePrecision), ("Acc", BinaryAccuracy)]:
            vals = {}
            for mode in modes:
                m = Cls()
                t0 = time.perf_counter()
                out = feed(m, logits, target, mode, chunk=2048 if mode != "one" else 1)
                dt_ms = (time.perf_counter() - t0) * 1000
                vals[mode] = float(out)
            base = vals["whole"]
            spread = max(abs(v - base) for v in vals.values())
            refv = float(ref[{"AUROC": "auroc", "AP": "ap", "Acc": "acc"}[mname]])
            err_ref = abs(base - refv)
            print(
                f"{mname:5s} whole={base:.8f} spread_vs_whole={spread:.3e} "
                f"err_vs_f64ref(whole)={err_ref:.3e}  "
                + " ".join(f"{mo}={vals[mo]:.6f}" for mo in modes)
            )


if __name__ == "__main__":
    main()
