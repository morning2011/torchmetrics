"""Task 335 end-to-end verification: distributed retrieval sync vs single-process merge."""
import json
import os
import subprocess
import sys
import time

ROOT = "/srv/fb2/morning2011/0335-torchmetrics-1-499a8c30"
SCRATCH = os.path.join(ROOT, "scratch_335")
RESULTS = os.path.join(SCRATCH, "results")
os.makedirs(RESULTS, exist_ok=True)

PY = sys.executable
TORCH_PATH = "/srv/fb2/shared/py3.12/torch-2.12.1"
ENV = dict(os.environ)
ENV["PYTHONPATH"] = os.pathsep.join([os.path.join(ROOT, "src"), TORCH_PATH, SCRATCH])
ENV["OMP_NUM_THREADS"] = "2"
ENV["MKL_NUM_THREADS"] = "2"

METRICS = ["MAP", "MRR", "Precision", "Recall", "HitRate", "NDCG", "RPrecision", "FallOut", "PRCurve"]
SMALL = dict(n_upd=6, recs=8)

# (metric, ws, scenario, layout, extra)
CORRECTNESS_CASES = []
for m in METRICS:
    for ws, scenario in [(2, "equal"), (2, "unequal"), (2, "zero"), (3, "unequal"), (3, "zero"), (4, "zero")]:
        for layout in ["grouped", "randq", "unique"]:
            CORRECTNESS_CASES.append((m, ws, scenario, layout, {}))
# varying per-update element lengths
for m in ["MAP", "MRR", "Precision", "NDCG", "PRCurve"]:
    CORRECTNESS_CASES.append((m, 2, "unequal", "grouped", {"vary_len": True}))
    CORRECTNESS_CASES.append((m, 3, "zero", "randq", {"vary_len": True}))

PERF_CASES = [
    ("MAP", 2, "equal", "grouped", {"n_upd": 1000, "recs": 16}),
    ("MAP", 2, "equal", "randq", {"n_upd": 1000, "recs": 16}),
    ("MRR", 2, "equal", "grouped", {"n_upd": 1000, "recs": 16}),
    ("NDCG", 2, "equal", "randq", {"n_upd": 1000, "recs": 16}),
    ("MAP", 4, "equal", "grouped", {"n_upd": 1000, "recs": 16}),
]


def max_abs_diff(a, b):
    if isinstance(a, dict) and a.get("__tensor__"):
        a = a["data"]
    if isinstance(b, dict) and b.get("__tensor__"):
        b = b["data"]
    if isinstance(a, list) and isinstance(b, list):
        assert len(a) == len(b), f"length mismatch {len(a)} vs {len(b)}"
        return max(max_abs_diff(x, y) for x, y in zip(a, b))
    if isinstance(a, bool) or isinstance(b, bool):
        return 0.0 if a == b else float("inf")
    if isinstance(a, (int, float)) and isinstance(b, (int, float)):
        return abs(float(a) - float(b))
    raise TypeError((type(a), type(b)))


def run_cmd(cmd, timeout):
    return subprocess.run(cmd, cwd=SCRATCH, env=ENV, capture_output=True, text=True, timeout=timeout)


def run_case(idx, case, perf=False):
    metric, ws, scenario, layout, extra = case
    n_upd = extra.get("n_upd", SMALL["n_upd"])
    recs = extra.get("recs", SMALL["recs"])
    vary_len = extra.get("vary_len", False)
    tag = f"{idx:03d}_{metric}_w{ws}_{scenario}_{layout}" + ("_vl" if vary_len else "") + ("_perf" if perf else "")
    dist_out = os.path.join(RESULTS, tag + "_dist.json")
    ref_out = os.path.join(RESULTS, tag + "_ref.json")
    spec = dict(metric=metric, scenario=scenario, layout=layout, n_upd=n_upd, recs=recs,
                vary_len=vary_len, ws=ws, out_path=dist_out, ref_path=ref_out)
    spec_arg = json.dumps(spec)
    port = 30000 + (idx % 500)

    t_start = time.perf_counter()
    try:
        d = run_cmd(
            [PY, "-m", "torch.distributed.run", "--nproc_per_node", str(ws),
             "--master_port", str(port), "verify_dist_worker.py", spec_arg],
            timeout=30 if not perf else 90,
        )
    except subprocess.TimeoutExpired:
        return False, f"[{tag}] DISTRIBUTED RUN TIMEOUT (>{'30' if not perf else '90'}s) — likely hang"
    wall = time.perf_counter() - t_start

    if d.returncode != 0:
        tail = (d.stderr or d.stdout or "")[-1500:]
        return False, f"[{tag}] dist failed rc={d.returncode} wall={wall:.1f}s\n{tail}"

    rank_payloads = []
    missing = []
    for r in range(ws):
        rank_file = dist_out + f".rank{r}"
        if not os.path.exists(rank_file):
            missing.append(r)
        else:
            with open(rank_file) as fh:
                rank_payloads.append(json.load(fh))
    if missing or len(rank_payloads) != ws:
        tail = (d.stderr or d.stdout or "")[-1500:]
        return False, f"[{tag}] missing rank result files {missing} (got {len(rank_payloads)}/{ws})\n{tail}"

    with open(dist_out) as fh:
        dist_file = json.load(fh)
    dist_val = dist_file["value"]
    rank_vals = [p["value"] for p in sorted(rank_payloads, key=lambda p: p["rank"])]
    for rv in rank_vals[1:]:
        if max_abs_diff(rank_vals[0], rv) > 1e-12:
            return False, f"[{tag}] ranks disagree: {rank_vals}"

    try:
        r = run_cmd([PY, "verify_ref.py", spec_arg], timeout=60)
    except subprocess.TimeoutExpired:
        return False, f"[{tag}] reference run timeout"
    if r.returncode != 0:
        return False, f"[{tag}] ref failed rc={r.returncode}\n{(r.stderr or r.stdout)[-1200:]}"
    with open(ref_out) as fh:
        ref_file = json.load(fh)
    ref_val = ref_file["value"]

    diff = max_abs_diff(dist_val, ref_val)
    max_rank_compute = max(p["elapsed_s"] for p in rank_payloads)

    problems = []
    if diff > 1e-6:
        problems.append(f"numerical diff {diff:.3e} > 1e-6")
    if not perf and max_rank_compute > 10.0:
        problems.append(f"compute+sync {max_rank_compute:.2f}s > 10s")
    if perf and max_rank_compute > 0.5:
        problems.append(f"PERF compute+sync {max_rank_compute:.3f}s > 0.5s")
    status = "PASS" if not problems else "FAIL"
    timing = f"dist_compute_max={max_rank_compute:.4f}s wall={wall:.1f}s ref={ref_file['elapsed_s']:.3f}s diff={diff:.2e}"
    print(f"{status} [{tag}] {timing}", flush=True)
    if problems:
        print("   -> " + "; ".join(problems), flush=True)
        return False, tag + " " + "; ".join(problems)
    return True, tag


def main():
    failures = []
    idx = 0
    print(f"=== correctness cases: {len(CORRECTNESS_CASES)} ===", flush=True)
    for case in CORRECTNESS_CASES:
        idx += 1
        ok, info = run_case(idx, case, perf=False)
        if not ok:
            failures.append(info)
    print(f"=== perf cases: {len(PERF_CASES)} ===", flush=True)
    for case in PERF_CASES:
        idx += 1
        ok, info = run_case(idx, case, perf=True)
        if not ok:
            failures.append(info)

    print("\n================ SUMMARY ================", flush=True)
    total = len(CORRECTNESS_CASES) + len(PERF_CASES)
    print(f"ran {total} cases, failures {len(failures)}", flush=True)
    for f in failures:
        print("FAILED: " + f, flush=True)
    sys.exit(1 if failures else 0)


if __name__ == "__main__":
    main()
