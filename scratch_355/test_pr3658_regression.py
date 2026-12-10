"""Exact regression tests from upstream PR #3658 (issue #3638), adapted to run standalone."""
import pytest
import torch
from sklearn.metrics import average_precision_score as sk_ap
from sklearn.metrics import roc_auc_score as sk_roc_auc_score

from torchmetrics.classification import (
    BinaryAUROC,
    BinaryPrecisionAtFixedRecall,
    BinaryPrecisionRecallCurve,
    BinaryRecallAtFixedPrecision,
    BinaryROC,
    BinarySensitivityAtSpecificity,
    BinarySpecificityAtSensitivity,
)
from torchmetrics.functional.classification import binary_auroc, binary_average_precision


def test_binary_auroc_exact_path_logits_dtype_and_batch_invariance():
    generator = torch.Generator().manual_seed(0)
    n = 20_000
    target = (torch.rand(n, generator=generator) < 0.3).long()
    logits = torch.where(
        target == 1,
        torch.randn(n, generator=generator) * 4 + 10,
        torch.randn(n, generator=generator) * 4 + 4,
    )
    expected = sk_roc_auc_score(target.numpy(), logits.double().numpy())

    for dtype in (torch.float32, torch.bfloat16):
        result = binary_auroc(logits.to(dtype), target, thresholds=None)
        assert torch.allclose(result.double(), torch.tensor(expected, dtype=torch.float64), atol=1e-3)

    preds = torch.where(
        target == 1,
        torch.randn(n, generator=generator) * 0.25 + 0.65,
        torch.randn(n, generator=generator) * 0.25 + 0.35,
    )
    expected = sk_roc_auc_score(target.numpy(), preds.numpy())
    results = []
    for batch_size in (8, 1024):
        metric = BinaryAUROC(thresholds=None)
        for i in range(0, n, batch_size):
            metric.update(preds[i : i + batch_size], target[i : i + batch_size])
        results.append(metric.compute())
    assert torch.allclose(results[0], results[1])
    assert torch.allclose(results[0].double(), torch.tensor(expected, dtype=torch.float64), atol=1e-3)


def test_binary_average_precision_exact_path_logits_dtype_invariance():
    generator = torch.Generator().manual_seed(0)
    n = 20_000
    target = (torch.rand(n, generator=generator) < 0.3).long()
    logits = torch.where(
        target == 1,
        torch.randn(n, generator=generator) * 4 + 10,
        torch.randn(n, generator=generator) * 4 + 4,
    )
    for dtype in (torch.float32, torch.bfloat16):
        scores = logits.to(dtype)
        expected = sk_ap(target.numpy(), scores.double().numpy())
        result = binary_average_precision(scores, target, thresholds=None)
        assert torch.allclose(result.double(), torch.tensor(expected, dtype=torch.float64), rtol=0, atol=1e-7)


def test_prc_normalization_none_raw_thresholds():
    preds = torch.tensor([-2.0, -0.5, 0.5, 2.0])
    target = torch.tensor([0, 0, 1, 1])
    raw_thresholds = preds.sort().values
    metric = BinaryPrecisionRecallCurve(thresholds=None, normalization=None)
    _, _, thresholds = metric(preds, target)
    assert torch.allclose(thresholds, raw_thresholds)
    default_metric = BinaryPrecisionRecallCurve(thresholds=None)
    _, _, default_thresholds = default_metric(preds, target)
    assert torch.allclose(default_thresholds, raw_thresholds.sigmoid())


def test_roc_normalization_none_raw_thresholds():
    preds = torch.tensor([-2.0, -0.5, 0.5, 2.0])
    target = torch.tensor([0, 0, 1, 1])
    raw_thresholds = preds.sort(descending=True).values
    metric = BinaryROC(thresholds=None, normalization=None)
    _, _, thresholds = metric(preds, target)
    assert torch.allclose(thresholds[1:], raw_thresholds)
    default_metric = BinaryROC(thresholds=None)
    _, _, default_thresholds = default_metric(preds, target)
    assert torch.allclose(default_thresholds[1:], raw_thresholds.sigmoid())


@pytest.mark.parametrize(
    "metric_cls,kwargs",
    [
        (BinaryPrecisionAtFixedRecall, {"min_recall": 1.0, "thresholds": None, "normalization": None}),
        (BinaryRecallAtFixedPrecision, {"min_precision": 0.7, "thresholds": None, "normalization": None}),
        (BinarySensitivityAtSpecificity, {"min_specificity": 1.0, "thresholds": None, "normalization": None}),
        (BinarySpecificityAtSensitivity, {"min_sensitivity": 1.0, "thresholds": None, "normalization": None}),
    ],
)
def test_fixed_point_normalization_none_raw_threshold(metric_cls, kwargs):
    preds = torch.tensor([-2.0, -0.5, 0.5, 2.0])
    target = torch.tensor([0, 0, 1, 1])
    metric = metric_cls(**kwargs)
    _, threshold = metric(preds, target)
    assert torch.allclose(threshold, torch.tensor(0.5)), (metric_cls.__name__, threshold)
