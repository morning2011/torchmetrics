import sys, time, torch
sys.path.insert(0, "src")
from torchmetrics.classification import BinaryAUROC, BinaryAccuracy, BinaryPrecisionRecallCurve
N=2_000_000
g=torch.Generator().manual_seed(1)
logits=torch.randn(N, generator=g)*5.0
target=torch.randint(0,2,(N,),generator=g)
print("threads:", torch.get_num_threads())
for name, m, fn in [
  ("AUROC default-validate", BinaryAUROC(thresholds=None), lambda: m.update(logits,target)),
  ("Acc default-validate", BinaryAccuracy(), lambda: m.update(logits,target)),
  ("PRC-bin T=1000 default-validate", BinaryPrecisionRecallCurve(thresholds=1000), lambda: m.update(logits,target)),
  ("AUROC validate=False", BinaryAUROC(thresholds=None, validate_args=False), lambda: m.update(logits,target)),
]:
    fn()  # warmup
    ts=[]
    for _ in range(5):
        t0=time.perf_counter(); fn(); ts.append(time.perf_counter()-t0)
    print(f"{name:38s} min={min(ts):.4f} med={sorted(ts)[2]:.4f}")
