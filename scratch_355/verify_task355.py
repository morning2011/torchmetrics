"""Task 355 acceptance verification.

Checks every clause of the task statement against the patched torchmetrics:
  1. Whole-batch / one-by-one / chunked / score-sorted / random-chunk updates give
     bit-identical AUROC, AP and Accuracy (exact path).
  2. fp32 / bf16 / fp16 results agree with a float64 reference (both the original
     f64 logits and the same dtype-quantized values promoted to f64).
  3. Binned mode is chunk-invariant too and keeps O(T) state.
  4. The issue #3638 reproduction now matches sklearn for confident logits.
  5. Performance budgets: binned N=2_000_000, T=1000 update < 1.0 s;
     non-binned N=2_000_000 update < 0.11 s (lean update path).
"""
import os
import sys
import time

import torch
from sklearn.metrics import accuracy_score, average_precision_score, roc_auc_score

sys.path.insert(0, "/srv/fb2/morning2011/0355-torchmetrics-3-8f0ec43c/src")

from torchmetrics.classification import (  # noqa: E402
    BinaryAccuracy,
    BinaryAUROC,
    BinaryAveragePrecision,
    BinaryPrecisionRecallCurve,
)

FAILS = []


def eq_exact_or_nan(a: torch.Tensor, b: torch.Tensor) -> bool:
    """Bitwise equality that also treats NaN positions/values as equal (empty threshold bins)."""
    if a.shape != b.shape:
        return False
    nan_a, nan_b = torch.isnan(a), torch.isnan(b)
    if not torch.equal(nan_a, nan_b):
        return False
    return torch.equal(a[~nan_a], b[~nan_b])


def check(name, cond, detail=""):
    status = "PASS" if cond else "FAIL"
    print(f"[{status}] {name} {detail}")
    if not cond:
        FAILS.append(name)


def feed(metric, logits, target, mode, chunk=4096):
    n = logits.numel()
    if mode == "whole":
        metric.update(logits, target)
    elif mode == "one":
        for i in range(n):
            metric.update(logits[i : i + 1], target[i : i + 1])
    elif mode == "chunks":
        for i in range(0, n, chunk):
            metric.update(logits[i : i + chunk], target[i : i + chunk])
    elif mode == "score_chunks":
        order = torch.argsort(logits, descending=True)
        ls, ts = logits[order], target[order]
        for i in range(0, n, chunk):
            metric.update(ls[i : i + chunk], ts[i : i + chunk])
    elif mode == "random_chunks":
        g = torch.Generator().manual_seed(99)
        perm = torch.randperm(n, generator=g)
        ls, ts = logits[perm], target[perm]
        for i in range(0, n, chunk):
            metric.update(ls[i : i + chunk], ts[i : i + chunk])
    else:
        raise ValueError(mode)
    return metric.compute()


MODES = ["whole", "chunks", "one", "score_chunks", "random_chunks"]


def invariance_suite():
    print("\n== 1. chunk-invariance (exact path), N=12000 ==")
    g = torch.Generator().manual_seed(20261209)
    n = 12_000
    # Mix of moderate and wide logits so score-sorted central chunks can sit inside [0,1].
    logits64 = torch.randn(n, generator=g, dtype=torch.float64) * 3.0
    target = (torch.rand(n, generator=g) < torch.sigmoid(logits64)).long()

    for dtype_name, dt in [("fp32", torch.float32), ("bf16", torch.bfloat16), ("fp16", torch.float16)]:
        logits = logits64.to(dt)
        for metric_name, Cls in [("AUROC", BinaryAUROC), ("AP", BinaryAveragePrecision), ("Acc", BinaryAccuracy)]:
            vals = {}
            for mode in MODES:
                m = Cls()
                vals[mode] = feed(m, logits, target, mode, chunk=1024 if mode != "one" else 1)
            base = vals["whole"]
            exact = all(torch.equal(v, base) for v in vals.values())
            spread = max(float((v - base).abs().max()) if v.numel() else 0.0 for v in vals.values())
            check(f"invariance {metric_name:5s} {dtype_name}", exact, f"max_abs_diff={spread:.3e}")

    print("\n== 2. dtype vs float64 reference ==")
    # Use the issue #3638 style confident-logits data (seed 0).
    g0 = torch.Generator().manual_seed(0)
    n0 = 20_000
    t0 = (torch.rand(n0, generator=g0) < 0.3).long()
    l0 = torch.where(
        t0 == 1,
        torch.randn(n0, generator=g0) * 4 + 10,
        torch.randn(n0, generator=g0) * 4 + 4,
    )  # fp32
    ref_auroc_f64orig = roc_auc_score(t0.numpy(), l0.double().numpy())
    ref_ap_f64orig = average_precision_score(t0.numpy(), l0.double().numpy())
    for dtype_name, dt in [("fp32", torch.float32), ("bf16", torch.bfloat16), ("fp16", torch.float16)]:
        x = l0.to(dt)
        ref_a = roc_auc_score(t0.numpy(), x.double().numpy())
        ref_p = average_precision_score(t0.numpy(), x.double().numpy())
        ref_c = accuracy_score(t0.numpy(), (torch.sigmoid(x.double()) > 0.5).long().numpy())
        a = float(BinaryAUROC()(x, t0))
        p = float(BinaryAveragePrecision()(x, t0))
        c = float(BinaryAccuracy()(x, t0))
        check(
            f"dtype {dtype_name} AUROC vs f64(same values)",
            abs(a - ref_a) < 1e-6,
            f"tm={a:.8f} ref={ref_a:.8f} d={abs(a-ref_a):.2e} | vs orig-f64 d={abs(a-ref_auroc_f64orig):.2e}",
        )
        check(
            f"dtype {dtype_name} AP vs f64(same values)",
            abs(p - ref_p) < 1e-6,
            f"tm={p:.8f} ref={ref_p:.8f} d={abs(p-ref_p):.2e} | vs orig-f64 d={abs(p-ref_ap_f64orig):.2e}",
        )
        check(f"dtype {dtype_name} Acc vs f64", abs(c - ref_c) < 1e-6, f"tm={c:.6f} ref={ref_c:.6f}")

    # The headline issue numbers: bf16 used to give ~0.79 AUROC / ~0.53 AP vs sklearn 0.854/0.729.
    xb = l0.to(torch.bfloat16)
    a_bf16 = float(BinaryAUROC()(xb, t0))
    p_bf16 = float(BinaryAveragePrecision()(xb, t0))
    check("issue3638 bf16 AUROC recovered", abs(a_bf16 - ref_auroc_f64orig) < 2e-3, f"auroc={a_bf16:.4f} ref={ref_auroc_f64orig:.4f}")
    check("issue3638 bf16 AP recovered", abs(p_bf16 - ref_ap_f64orig) < 2e-3, f"ap={p_bf16:.4f} ref={ref_ap_f64orig:.4f}")

    # Batch-size dependence dataset from the issue (logits mostly inside [0,1]).
    xp = torch.where(
        t0 == 1,
        torch.randn(n0, generator=g0) * 0.25 + 0.65,
        torch.randn(n0, generator=g0) * 0.25 + 0.35,
    )
    ref_bs = roc_auc_score(t0.numpy(), xp.numpy())
    outs = []
    for bs in (8, 1024, 1):
        m = BinaryAUROC()
        for i in range(0, n0, bs):
            m.update(xp[i : i + bs], t0[i : i + bs])
        outs.append(float(m.compute()))
    check("issue3638 batch-size invariance", abs(outs[0] - outs[1]) == 0.0 and abs(outs[2] - outs[0]) == 0.0,
          f"bs8={outs[0]:.6f} bs1024={outs[1]:.6f} bs1={outs[2]:.6f} ref={ref_bs:.6f}")
    check("issue3638 batch result matches sklearn", abs(outs[0] - ref_bs) < 1e-3, f"d={abs(outs[0]-ref_bs):.2e}")


def binned_suite():
    print("\n== 3. binned mode invariance + O(T) state ==")
    g = torch.Generator().manual_seed(7)
    n, T = 12_000, 200
    logits = torch.randn(n, generator=g) * 3.0
    target = torch.randint(0, 2, (n,), generator=g)
    thresholds = torch.linspace(0, 1, T)

    for Cls, name in [(BinaryPrecisionRecallCurve, "PRC"), (BinaryAUROC, "AUROC"), (BinaryAveragePrecision, "AP")]:
        kwargs = {"thresholds": thresholds}
        refs = {}
        for mode in MODES:
            m = Cls(**kwargs)
            out = feed(m, logits, target, mode, chunk=512 if mode != "one" else 1)
            if Cls is BinaryPrecisionRecallCurve:
                # compare the confmat state (chunk-invariant) and scalar-free curve arrays
                refs[mode] = (m.confmat.clone(), out[0].clone(), out[1].clone())
            else:
                refs[mode] = out.clone()
        base = refs["whole"]
        if Cls is BinaryPrecisionRecallCurve:
            ok = all(
                torch.equal(r[0], base[0])
                and eq_exact_or_nan(r[1], base[1])
                and eq_exact_or_nan(r[2], base[2])
                for r in refs.values()
            )
        else:
            ok = all(torch.equal(r, base) for r in refs.values())
        check(f"binned {name} chunk-invariant", ok)

    # O(T) state: the binned metric must not retain per-sample tensors.
    m = BinaryPrecisionRecallCurve(thresholds=1000)
    m.update(torch.randn(100_000) * 5, torch.randint(0, 2, (100_000,)))
    state_elems = sum(v.numel() for k, v in m.metric_state.items() if isinstance(v, torch.Tensor))
    has_preds_list = hasattr(m, "preds") and isinstance(getattr(m, "preds"), list) and len(m.preds) > 0
    check("binned state is O(T)", (not has_preds_list) and state_elems <= 12 * 1000 + 10,
          f"state_tensor_elems={state_elems} (T=1000), preds_list={has_preds_list}")

    # Binned correctness vs the exact fp64 logit-space reference (the class resolves logits to the
    # logit grid, which is algebraically sigmoid(logits) >= thresholds).
    torch.manual_seed(11)
    lp = torch.randn(2000) * 2.0
    yp = torch.randint(0, 2, (2000,))
    tt = torch.linspace(0, 1, 50)
    m = BinaryPrecisionRecallCurve(thresholds=tt, validate_args=False)
    m.update(lp, yp)
    cm = m.confmat
    grid_logit = torch.logit(tt.double())
    pred_pos = lp.double().unsqueeze(-1) >= grid_logit.unsqueeze(0)
    tp = ((yp.unsqueeze(-1) == 1) & pred_pos).sum(0)
    fp = ((yp.unsqueeze(-1) == 0) & pred_pos).sum(0)
    check("binned confmat matches fp64 logit-grid reference",
          torch.equal(cm[:, 1, 1], tp) and torch.equal(cm[:, 0, 1], fp),
          f"max tp diff={int((cm[:,1,1]-tp).abs().max())}")


def perf_suite():
    print("\n== 4. performance budgets (N=2,000,000) ==")
    torch.set_num_threads(min(12, os.cpu_count() or 1))
    N, T = 2_000_000, 1000
    g = torch.Generator().manual_seed(1)
    logits = torch.randn(N, generator=g) * 5.0
    target = torch.randint(0, 2, (N,), generator=g)

    def min_time(fn, repeats=3):
        for _ in range(1):
            fn()
        best = float("inf")
        for _ in range(repeats):
            t0 = time.perf_counter()
            fn()
            best = min(best, time.perf_counter() - t0)
        return best

    mb = BinaryPrecisionRecallCurve(thresholds=T, validate_args=False)
    t_bin = min_time(lambda: mb.update(logits, target), repeats=3)
    check("binned update < 1.0 s (2M x 1000)", t_bin < 1.0, f"min_update={t_bin:.4f}s")

    mn = BinaryAUROC(thresholds=None, validate_args=False)
    t_nonbin = min_time(lambda: mn.update(logits, target), repeats=5)
    check("non-binned update < 0.11 s (2M)", t_nonbin < 0.11, f"min_update={t_nonbin:.4f}s")

    # Default-validation path is the out-of-box experience; report it too.
    mv = BinaryAUROC(thresholds=None, validate_args=True)
    t_val = min_time(lambda: mv.update(logits, target), repeats=3)
    print(f"[INFO] non-binned update with validate_args=True: min={t_val:.4f}s")
    mbv = BinaryPrecisionRecallCurve(thresholds=T, validate_args=True)
    t_bin_val = min_time(lambda: mbv.update(logits, target), repeats=3)
    print(f"[INFO] binned update with validate_args=True: min={t_bin_val:.4f}s")


if __name__ == "__main__":
    invariance_suite()
    binned_suite()
    perf_suite()
    print("\n" + ("=" * 60))
    if FAILS:
        print(f"VERIFICATION FAILED: {len(FAILS)} check(s): {FAILS}")
        sys.exit(1)
    print("ALL TASK-355 ACCEPTANCE CHECKS PASSED")
