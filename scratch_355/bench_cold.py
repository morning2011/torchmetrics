import sys, time, torch
sys.path.insert(0, "src")
from torchmetrics.classification import BinaryAUROC, BinaryPrecisionRecallCurve
N, T = 2_000_000, 1000
g = torch.Generator().manual_seed(1)
logits = torch.randn(N, generator=g)*5.0
target = torch.randint(0,2,(N,),generator=g)
thr = torch.linspace(0,1,T)
# truly cold: fresh metric, single timed update, default validate_args
m = BinaryPrecisionRecallCurve(thresholds=T)
t0=time.perf_counter(); m.update(logits,target); print(f"COLD binned T=1000 default-validate single update: {time.perf_counter()-t0:.4f}s")
m2 = BinaryAUROC(thresholds=None)
t0=time.perf_counter(); m2.update(logits,target); print(f"COLD non-binned AUROC default-validate single update: {time.perf_counter()-t0:.4f}s")
m3 = BinaryPrecisionRecallCurve(thresholds=T, validate_args=False)
t0=time.perf_counter(); m3.update(logits,target); print(f"COLD binned T=1000 no-validate single update: {time.perf_counter()-t0:.4f}s")
