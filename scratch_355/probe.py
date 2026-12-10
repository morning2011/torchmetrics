"""Probe chunk-invariance with score-sorted small chunks and perf at scale."""
import sys
import time

import torch

sys.path.insert(0, "/srv/fb2/morning2011/0355-torchmetrics-3-8f0ec43c/src")

from torchmetrics.classification import BinaryAUROC, BinaryAveragePrecision, BinaryAccuracy
from torchmetrics.functional.classification import binary_auroc, binary_average_precision, binary_accuracy


def score_chunk_feed(Cls, logits, target, n_chunks):
    order = torch.argsort(logits, descending=True)
    ls, ts = logits[order], target[order]
    m = Cls()
    n = logits.numel()
    bounds = torch.linspace(0, n, n_chunks + 1).long()
    for a, b in zip(bounds[:-1], bounds[1:]):
        m.update(ls[a:b], ts[a:b])
    return float(m.compute())


def main():
    torch.set_num_threads(max(1, os_cpu()))
    g = torch.Generator().manual_seed(7)
    n = 50_000
    scale = 3.0  # logits spread such that central score chunks sit inside [0,1]
    logits64 = torch.randn(n, generator=g, dtype=torch.float64) * scale
    target = (torch.rand(n, generator=g) < torch.sigmoid(logits64)).long()

    print("== score-sorted chunk count sweep (fp32 logits) ==")
    logits = logits64.to(torch.float32)
    whole = float(BinaryAUROC()(logits, target))
    ap_whole = float(BinaryAveragePrecision()(logits, target))
    acc_whole = float(BinaryAccuracy()(logits, target))
    print(f"whole: auroc={whole:.8f} ap={ap_whole:.8f} acc={acc_whole:.6f}")
    for nc in [2, 4, 8, 16, 32, 64, 128]:
        a = score_chunk_feed(BinaryAUROC, logits, target, nc)
        p = score_chunk_feed(BinaryAveragePrecision, logits, target, nc)
        c = score_chunk_feed(BinaryAccuracy, logits, target, nc)
        print(f"n_chunks={nc:4d} auroc={a:.8f} d={a-whole:+.2e} | ap={p:.8f} d={p-ap_whole:+.2e} | acc={c:.6f} d={c-acc_whole:+.2e}")

    print("\n== extreme high-confidence fp16/bf16 ==")
    n2 = 10_000
    lx = torch.cat([
        torch.full((n2 // 2,), 30.0),
        torch.full((n2 // 2,), -30.0),
        torch.randn(n2 // 2) * 0.5,
        torch.randn(n2 // 2) * 0.5,
    ])
    ty = torch.cat([
        torch.ones(n2 // 2, dtype=torch.long),
        torch.zeros(n2 // 2, dtype=torch.long),
        torch.randint(0, 2, (n2 // 2,)),
        torch.randint(0, 2, (n2 // 2,)),
    ])
    for dt in [torch.float32, torch.bfloat16, torch.float16]:
        l = lx.to(dt)
        ref = binary_auroc(l.to(torch.float64), ty)
        w = float(BinaryAUROC()(l, ty))
        one = float(score_chunk_feed(BinaryAUROC, l, ty, n2))  # each sample own chunk (sorted)
        print(f"{str(dt):15s} ref_f64={float(ref):.8f} whole={w:.8f} sorted_one={one:.8f}")

    print("\n== perf: N=2,000,000 T=1000 ==")
    N, T = 2_000_000, 1000
    g2 = torch.Generator().manual_seed(1)
    big_logits = torch.randn(N, generator=g2) * 5.0
    big_target = torch.randint(0, 2, (N,), generator=g2)
    thr = torch.linspace(0, 1, T)

    # binned metric update (class path)
    from torchmetrics.classification import BinaryPrecisionRecallCurve
    m = BinaryPrecisionRecallCurve(thresholds=T)
    t0 = time.perf_counter()
    m.update(big_logits, big_target)
    torch.testing.assert_close  # noop
    t_bin = time.perf_counter() - t0
    print(f"binned class update: {t_bin:.3f} s")

    # non-binned update
    m2 = BinaryAUROC(thresholds=None)
    t0 = time.perf_counter()
    m2.update(big_logits, big_target)
    t_nonbin = time.perf_counter() - t0
    print(f"non-binned class update: {t_nonbin:.4f} s")

    # functional binned update directly (format included? time full functional update chain)
    from torchmetrics.functional.classification.precision_recall_curve import (
        _binary_precision_recall_curve_format,
        _binary_precision_recall_curve_update,
    )
    t0 = time.perf_counter()
    pf, tf, th = _binary_precision_recall_curve_format(big_logits, big_target, thr)
    st = _binary_precision_recall_curve_update(pf, tf, th)
    t_func_bin = time.perf_counter() - t0
    print(f"binned functional format+update: {t_func_bin:.3f} s (state type {type(st).__name__}, {st.numel()} elems)")


def os_cpu():
    import os
    return os.cpu_count() or 1


if __name__ == "__main__":
    main()
