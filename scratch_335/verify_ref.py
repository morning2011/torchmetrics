"""Single-process reference: merge all ranks' shards in rank order and compute the metric."""
import json
import sys
import time

sys.path.insert(0, "/srv/fb2/morning2011/0335-torchmetrics-1-499a8c30/scratch_335")
from data335 import build_case_batches, serialize  # noqa: E402

from verify_dist_worker import METRICS  # noqa: E402


def main() -> None:
    spec = json.loads(sys.argv[1])
    metric_cls = METRICS[spec["metric"]]
    metric = metric_cls(empty_target_action="neg") if spec["metric"] != "FallOut" else metric_cls()

    _, merged = build_case_batches(
        spec["ws"], spec["scenario"], spec["n_upd"], spec["recs"], spec["layout"], spec.get("vary_len", False)
    )
    for idx, preds, target in merged:
        metric.update(preds, target, idx)

    t0 = time.perf_counter()
    value = metric.compute()
    elapsed = time.perf_counter() - t0

    with open(spec["ref_path"], "w") as fh:
        json.dump({"value": serialize(value), "elapsed_s": elapsed}, fh)
    print("REF_RESULT " + json.dumps({"elapsed_s": elapsed, "value": serialize(value)}), flush=True)


if __name__ == "__main__":
    main()
