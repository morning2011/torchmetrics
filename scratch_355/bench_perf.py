"""Careful perf benchmark for task 355 budgets:
- binned: N=2,000,000, T=1000 class update <= 1.0 s
- non-binned: N=2,000,000 class update <= 0.11 s
Reports min/median over repeats, with and without validation.
"""
import statistics
import sys
import time

import torch

sys.path.insert(0, "/srv/fb2/morning2011/0355-torchmetrics-3-8f0ec43c/src")

from torchmetrics.classification import BinaryAUROC, BinaryPrecisionRecallCurve  # noqa: E402
from torchmetrics.functional.classification.precision_recall_curve import (  # noqa: E402
    _binary_precision_recall_curve_format,
    _binary_multi_threshold_confmat,
)


def timeit(fn, repeats=5, warmup=1):
    for _ in range(warmup):
        fn()
    torch.ones(1).sum()  # sync-ish noop on cpu
    samples = []
    for _ in range(repeats):
        t0 = time.perf_counter()
        fn()
        samples.append(time.perf_counter() - t0)
    return min(samples), statistics.median(samples), samples


def main():
    print("threads:", torch.get_num_threads(), "cpus:", __import__("os").cpu_count())
    N, T = 2_000_000, 1000
    g = torch.Generator().manual_seed(1)
    logits = torch.randn(N, generator=g) * 5.0
    target = torch.randint(0, 2, (N,), generator=g)
    thr = torch.linspace(0, 1, T)

    # ---- binned class (dual-grid streaming state) ----
    for validate in (False, True):
        m = BinaryPrecisionRecallCurve(thresholds=T, validate_args=validate)
        mn, med, samples = timeit(lambda: m.update(logits, target), repeats=5)
        print(f"binned class update validate={validate}: min={mn:.4f} med={med:.4f} samples={[round(s,3) for s in samples]}")
        print("   state elems:", m.confmat_prob.numel() + m.confmat_logits.numel() + m.logits_flag.numel(),
              "flag:", int(m.logits_flag))

    # ---- binned functional kernel only (single grid, normalized path) ----
    def func_bin():
        pf, tf, th = _binary_precision_recall_curve_format(logits, target, thr)
        return _binary_multi_threshold_confmat(pf, tf, th)
    mn, med, samples = timeit(func_bin, repeats=5)
    print(f"binned functional format+kernel: min={mn:.4f} med={med:.4f}")

    def kernel_raw_logit():
        return _binary_multi_threshold_confmat(logits, target, thr, threshold_space="logit")
    mn, med, _ = timeit(kernel_raw_logit, repeats=5)
    print(f"binned kernel logit-grid on raw fp32: min={mn:.4f} med={med:.4f}")

    # ---- non-binned class update ----
    for validate in (False, True):
        m2 = BinaryAUROC(thresholds=None, validate_args=validate)
        mn, med, samples = timeit(lambda: m2.update(logits, target), repeats=7)
        print(f"non-binned BinaryAUROC update validate={validate}: min={mn:.4f} med={med:.4f} samples={[round(s,3) for s in samples]}")

    # ---- raw append floor (what the exact path must do) ----
    lst = []
    def append_only():
        lst.append(logits.flatten())
        lst.append(target.flatten())
    mn, med, _ = timeit(append_only, repeats=7)
    print(f"raw flatten+append floor: min={mn:.4f} med={med:.4f}")

    # ---- validation cost alone ----
    from torchmetrics.functional.classification.precision_recall_curve import (
        _binary_precision_recall_curve_tensor_validation,
    )
    mn, med, _ = timeit(lambda: _binary_precision_recall_curve_tensor_validation(logits, target, None), repeats=5)
    print(f"tensor validation alone: min={mn:.4f} med={med:.4f}")

    # ---- end-to-end compute after one update (not budgeted, but informative) ----
    m3 = BinaryAUROC(thresholds=None, validate_args=False)
    m3.update(logits, target)
    t0 = time.perf_counter(); v = m3.compute(); print(f"non-binned compute (N=2M): {time.perf_counter()-t0:.3f}s auroc={float(v):.6f}")
    m4 = BinaryPrecisionRecallCurve(thresholds=T, validate_args=False)
    m4.update(logits, target)
    t0 = time.perf_counter(); p, r, t = m4.compute(); print(f"binned compute (T=1000): {time.perf_counter()-t0:.3f}s")


if __name__ == "__main__":
    main()
