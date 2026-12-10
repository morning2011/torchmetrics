# Copyright The Lightning team.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
from functools import partial
import warnings

import pytest
import torch
from scipy.stats import pearsonr

from torchmetrics.functional.regression.concordance import _concordance_corrcoef_compute
from torchmetrics.functional.regression.pearson import _pearson_corrcoef_compute, pearson_corrcoef
from torchmetrics.regression.concordance import ConcordanceCorrCoef
from torchmetrics.regression.pearson import PearsonCorrCoef, _final_aggregation
from unittests import BATCH_SIZE, EXTRA_DIM, NUM_BATCHES, _Input
from unittests._helpers import seed_all
from unittests._helpers.testers import MetricTester

seed_all(42)


_single_target_inputs1 = _Input(
    preds=torch.rand(NUM_BATCHES, BATCH_SIZE),
    target=torch.rand(NUM_BATCHES, BATCH_SIZE),
)

_single_target_inputs2 = _Input(
    preds=torch.randn(NUM_BATCHES, BATCH_SIZE),
    target=torch.randn(NUM_BATCHES, BATCH_SIZE),
)


_multi_target_inputs1 = _Input(
    preds=torch.rand(NUM_BATCHES, BATCH_SIZE, EXTRA_DIM),
    target=torch.rand(NUM_BATCHES, BATCH_SIZE, EXTRA_DIM),
)

_multi_target_inputs2 = _Input(
    preds=torch.randn(NUM_BATCHES, BATCH_SIZE, EXTRA_DIM),
    target=torch.randn(NUM_BATCHES, BATCH_SIZE, EXTRA_DIM),
)


def _reference_scipy_pearson(preds, target):
    if preds.ndim == 2:
        return [pearsonr(t.numpy(), p.numpy())[0] for t, p in zip(target.T, preds.T)]
    return pearsonr(target.numpy(), preds.numpy())[0]


@pytest.mark.parametrize(
    ("preds", "target"),
    [
        (_single_target_inputs1.preds, _single_target_inputs1.target),
        (_single_target_inputs2.preds, _single_target_inputs2.target),
        (_multi_target_inputs1.preds, _multi_target_inputs1.target),
        (_multi_target_inputs2.preds, _multi_target_inputs2.target),
    ],
)
class TestPearsonCorrCoef(MetricTester):
    """Test class for `PearsonCorrCoef` metric."""

    atol = 1e-3

    @pytest.mark.parametrize("compute_on_cpu", [True, False])
    @pytest.mark.parametrize("ddp", [pytest.param(True, marks=pytest.mark.DDP), False])
    def test_pearson_corrcoef(self, preds, target, compute_on_cpu, ddp):
        """Test class implementation of metric."""
        num_outputs = EXTRA_DIM if preds.ndim == 3 else 1
        self.run_class_metric_test(
            ddp=ddp,
            preds=preds,
            target=target,
            metric_class=PearsonCorrCoef,
            reference_metric=_reference_scipy_pearson,
            metric_args={"num_outputs": num_outputs, "compute_on_cpu": compute_on_cpu},
        )

    def test_pearson_corrcoef_functional(self, preds, target):
        """Test functional implementation of metric."""
        self.run_functional_metric_test(
            preds=preds, target=target, metric_functional=pearson_corrcoef, reference_metric=_reference_scipy_pearson
        )

    def test_pearson_corrcoef_differentiability(self, preds, target):
        """Test the differentiability of the metric, according to its `is_differentiable` attribute."""
        num_outputs = EXTRA_DIM if preds.ndim == 3 else 1
        self.run_differentiability_test(
            preds=preds,
            target=target,
            metric_module=partial(PearsonCorrCoef, num_outputs=num_outputs),
            metric_functional=pearson_corrcoef,
        )

    def test_pearson_corrcoef_half_cpu(self, preds, target):
        """Test dtype support of the metric on CPU."""
        num_outputs = EXTRA_DIM if preds.ndim == 3 else 1
        self.run_precision_test_cpu(preds, target, partial(PearsonCorrCoef, num_outputs=num_outputs), pearson_corrcoef)

    @pytest.mark.skipif(not torch.cuda.is_available(), reason="test requires cuda")
    def test_pearson_corrcoef_half_gpu(self, preds, target):
        """Test dtype support of the metric on GPU."""
        num_outputs = EXTRA_DIM if preds.ndim == 3 else 1
        self.run_precision_test_gpu(preds, target, partial(PearsonCorrCoef, num_outputs=num_outputs), pearson_corrcoef)


def test_error_on_different_shape():
    """Test that error is raised on different shapes of input."""
    metric = PearsonCorrCoef(num_outputs=1)
    with pytest.raises(RuntimeError, match="Predictions and targets are expected to have the same shape"):
        metric(torch.randn(100), torch.randn(50))

    metric = PearsonCorrCoef(num_outputs=5)
    with pytest.raises(ValueError, match="Expected both predictions and target to be either 1- or 2-.*"):
        metric(torch.randn(100, 2, 5), torch.randn(100, 2, 5))

    metric = PearsonCorrCoef(num_outputs=2)
    with pytest.raises(ValueError, match="Expected argument `num_outputs` to match the second dimension of input.*"):
        metric(torch.randn(100, 5), torch.randn(100, 5))


def test_1d_input_allowed():
    """Check that both input of the form [N,] and [N,1] is allowed with default num_outputs argument."""
    assert isinstance(pearson_corrcoef(torch.randn(10, 1), torch.randn(10, 1)), torch.Tensor)
    assert isinstance(pearson_corrcoef(torch.randn(10), torch.randn(10)), torch.Tensor)


@pytest.mark.parametrize("shapes", [(5,), (1, 5), (2, 5)])
def test_final_aggregation_function(shapes):
    """Test that final aggregation function can take various shapes of input."""
    input_fn = lambda: torch.rand(shapes)
    output = _final_aggregation(
        input_fn(), input_fn(), input_fn(), input_fn(), input_fn(), torch.randint(10, shapes)
    )
    assert all(isinstance(out, torch.Tensor) for out in output)
    assert all(out.ndim == input_fn().ndim - 1 for out in output)


def test_final_aggregation_no_inplace_change():
    """Test that final aggregation function does not change the input tensors in place."""
    n_devices = 2
    n_outputs = 100
    n_repeats = 2

    mean_x = torch.randn(n_devices, n_outputs)
    mean_y = torch.randn(n_devices, n_outputs)
    var_x = torch.randn(n_devices, n_outputs)
    var_y = torch.randn(n_devices, n_outputs)
    corr_xy = torch.randn(n_devices, n_outputs)
    n_total = torch.randint(1, 100, (n_devices, n_outputs))

    _mean_x = mean_x.clone()
    _mean_y = mean_y.clone()
    _var_x = var_x.clone()
    _var_y = var_y.clone()
    _corr_xy = corr_xy.clone()
    _n_total = n_total.clone()

    for _ in range(n_repeats):
        _final_aggregation(_mean_x, _mean_y, _var_x, _var_y, _corr_xy, _n_total)

    assert torch.allclose(_mean_x, mean_x), f"Mean X drift: mean={(_mean_x - mean_x).abs().mean().item()}"
    assert torch.allclose(_mean_y, mean_y), f"Mean Y drift: mean={(_mean_y - mean_y).abs().mean().item()}"
    assert torch.allclose(_var_x, var_x), f"Var X drift: mean={(_var_x - var_x).abs().mean().item()}"
    assert torch.allclose(_var_y, var_y), f"Var Y drift: mean={(_var_y - var_y).abs().mean().item()}"
    assert torch.allclose(_corr_xy, corr_xy), f"Corr XY drift: mean={(_corr_xy - corr_xy).abs().mean().item()}"
    assert torch.allclose(_n_total, n_total), f"N Total drift: mean={(_n_total - n_total).abs().mean().item()}"


def test_final_aggregation_with_empty_devices():
    """Test that final aggregation function can handle the case where some devices have no data."""
    n_devices = 4
    n_outputs = 5
    mean_x = torch.randn(n_devices, n_outputs)
    mean_y = torch.randn(n_devices, n_outputs)
    var_x = torch.randn(n_devices, n_outputs).abs()
    var_y = torch.randn(n_devices, n_outputs).abs()
    corr_xy = torch.randn(n_devices, n_outputs)
    n_total = torch.randint(1, 100, (n_devices, n_outputs))

    for x in [mean_x, mean_y, var_x, var_y, corr_xy, n_total]:
        x[:2] = 0

    # Current
    mean_x_cur, mean_y_cur, var_x_cur, var_y_cur, corr_xy_cur, n_total_cur = _final_aggregation(
        mean_x, mean_y, var_x, var_y, corr_xy, n_total
    )
    # Expected
    mean_x_exp, mean_y_exp, var_x_exp, var_y_exp, corr_xy_exp, n_total_exp = _final_aggregation(
        mean_x[2:], mean_y[2:], var_x[2:], var_y[2:], corr_xy[2:], n_total[2:]
    )

    assert torch.allclose(mean_x_cur, mean_x_exp), f"mean_x: {mean_x_cur} (expected: {mean_x_exp})"
    assert torch.allclose(mean_y_cur, mean_y_exp), f"mean_y: {mean_y_cur} (expected: {mean_y_exp})"
    assert torch.allclose(var_x_cur, var_x_exp), f"var_x: {var_x_cur} (expected: {var_x_exp})"
    assert torch.allclose(var_y_cur, var_y_exp), f"var_y: {var_y_cur} (expected: {var_y_exp})"
    assert torch.allclose(corr_xy_cur, corr_xy_exp), f"corr_xy: {corr_xy_cur} (expected: {corr_xy_exp})"
    assert torch.allclose(n_total_cur, n_total_exp), f"n_total: {n_total_cur} (expected: {n_total_exp})"


@pytest.mark.parametrize(
    ("dtype", "scale"),
    [
        (torch.float16, 1e-6),
        (torch.float32, 1e-32),
        (torch.float64, 1e-256),
    ],
)
def test_pearsons_warning_on_small_input(dtype, scale):
    """Check that a user warning is raised when the data underflows to an effectively constant input."""
    preds = scale * torch.randn(100, dtype=dtype)
    target = scale * torch.randn(100, dtype=dtype)
    with pytest.warns(UserWarning, match="The variance of predictions or target is close to zero.*"):
        pearson_corrcoef(preds, target)


def test_small_but_nonconstant_input_does_not_warn():
    """Non-constant data, even at a very small scale, is not treated as constant."""
    preds = 1e-4 * torch.randn(100, dtype=torch.float16)
    target = 1e-4 * torch.randn(100, dtype=torch.float16)
    with warnings.catch_warnings():
        warnings.simplefilter("error", UserWarning)
        result = pearson_corrcoef(preds, target)
    assert torch.isfinite(result)


def test_single_sample_update():
    """See issue: https://github.com/Lightning-AI/torchmetrics/issues/2014."""
    metric = PearsonCorrCoef()

    # Works
    metric(torch.tensor([3.0, -0.5, 2.0, 7.0]), torch.tensor([2.5, 0.0, 2.0, 8.0]))
    res1 = metric.compute()
    metric.reset()
    metric(torch.tensor([3.0]), torch.tensor([2.5]))
    metric(torch.tensor([-0.5]), torch.tensor([0.0]))
    metric(torch.tensor([2.0]), torch.tensor([2.0]))
    metric(torch.tensor([7.0]), torch.tensor([8.0]))
    res2 = metric.compute()
    assert torch.allclose(res1, res2)


def test_overwrite_reference_inputs():
    """Test that the normalizations does not overwrite inputs.

    Variables var_x, var_y, corr_xy are references to the object variables and get incorrectly scaled down such that
    when you update again and compute you get very wrong values.

    """
    y = torch.randn(100)
    y_pred = y + torch.randn(y.shape) / 5
    # Initialize Pearson correlation coefficient metric
    pearson = PearsonCorrCoef()
    # Compute the Pearson correlation coefficient
    correlation = pearson(y, y_pred)

    pearson = PearsonCorrCoef()
    for lower, upper in [(0, 33), (33, 66), (66, 99), (99, 100)]:
        pearson.update(torch.tensor(y[lower:upper]), torch.tensor(y_pred[lower:upper]))
        pearson.compute()

    assert torch.isclose(pearson.compute(), correlation)


def test_corner_cases():
    """Test corner cases with zero variances.

    See issue: https://github.com/Lightning-AI/torchmetrics/issues/2920

    """
    y_pred = torch.tensor([[-0.1816, 0.6568, 0.9788, -0.1425], [-0.4111, 0.3940, 1.4834, 0.1322]])
    y_true = torch.tensor([[4.0268, 5.9401, 1.0000, 1.0000], [6.4956, 5.6684, 1.0000, 1.0000]])
    pearson_corr = PearsonCorrCoef(num_outputs=4)
    result = pearson_corr(y_pred, y_true)
    assert torch.allclose(result, torch.tensor([-1.0, 1.0, float("nan"), float("nan")]), equal_nan=True)


@pytest.mark.parametrize("num_outputs", [1, 2, 3])
def test_pearson_update_shape(num_outputs: int):
    """Test that the shape of the update is correct."""

    def _assert_shapes(metric):
        assert metric.mean_x.shape == (num_outputs,)
        assert metric.mean_y.shape == (num_outputs,)
        assert metric.var_x.shape == (num_outputs,)
        assert metric.var_y.shape == (num_outputs,)
        assert metric.corr_xy.shape == (num_outputs,)
        assert metric.n_total.shape == (num_outputs,)

    preds = torch.randn(num_outputs)
    target = torch.randn(num_outputs)
    metric = PearsonCorrCoef(num_outputs=num_outputs)
    metric.update(preds, target)
    _assert_shapes(metric)

    preds_additional_dim = torch.randn(1, num_outputs)
    target_additional_dim = torch.randn(1, num_outputs)
    metric.update(preds_additional_dim, target_additional_dim)
    _assert_shapes(metric)

    preds_multi = torch.randn(10, num_outputs)
    target_multi = torch.randn(10, num_outputs)
    metric.update(preds_multi, target_multi)
    _assert_shapes(metric)


def _distributed_aggregate(metric_class, preds_chunks, target_chunks, num_outputs):
    """Mimic the per-process state synchronization and final aggregation done in distributed mode."""
    metrics = []
    for chunk_preds, chunk_target in zip(preds_chunks, target_chunks):
        metric = metric_class(num_outputs=num_outputs)
        if chunk_preds.numel():
            metric.update(chunk_preds, chunk_target)
        metrics.append(metric)

    mean_x = torch.stack([m.mean_x for m in metrics])
    mean_y = torch.stack([m.mean_y for m in metrics])
    var_x = torch.stack([m.var_x for m in metrics])
    var_y = torch.stack([m.var_y for m in metrics])
    corr_xy = torch.stack([m.corr_xy for m in metrics])
    n_total = torch.stack([m.n_total for m in metrics])
    return _final_aggregation(mean_x, mean_y, var_x, var_y, corr_xy, n_total)


@pytest.mark.parametrize("metric_class", [PearsonCorrCoef, ConcordanceCorrCoef])
def test_locally_constant_data_matches_single_process(metric_class):
    """Data constant on each process but varying after merging must not be reported as nan.

    See issue: https://github.com/Lightning-AI/torchmetrics/issues/2920 and the distributed follow-ups.
    """

    preds = torch.tensor([1.0, 1.0, 2.0, 2.0])
    target = torch.tensor([3.0, 3.0, 5.0, 5.0])

    single = metric_class()
    expected = single(preds, target)

    agg = _distributed_aggregate(metric_class, [preds[:2], preds[2:]], [target[:2], target[2:]], num_outputs=1)
    if metric_class is ConcordanceCorrCoef:
        result = _concordance_corrcoef_compute(*agg)
    else:
        result = _pearson_corrcoef_compute(*agg)

    assert torch.allclose(result, expected, equal_nan=True, atol=1e-4)
    assert torch.isfinite(result).all()


@pytest.mark.parametrize("metric_class", [PearsonCorrCoef, ConcordanceCorrCoef])
def test_single_sample_per_process_matches_single_process(metric_class):
    """One observation per process must give the same result as a single batch."""

    preds = torch.tensor([3.0, -0.5, 2.0, 7.0])
    target = torch.tensor([2.5, 0.0, 2.0, 8.0])

    single = metric_class()
    expected = single(preds, target)

    chunks = [(0, 1), (1, 2), (2, 3), (3, 4)]
    agg = _distributed_aggregate(
        metric_class,
        [preds[i:j] for i, j in chunks],
        [target[i:j] for i, j in chunks],
        num_outputs=1,
    )
    result = (
        _concordance_corrcoef_compute(*agg)
        if metric_class is ConcordanceCorrCoef
        else _pearson_corrcoef_compute(*agg)
    )
    assert torch.allclose(result, expected, equal_nan=True, atol=1e-4)


@pytest.mark.parametrize("metric_class", [PearsonCorrCoef, ConcordanceCorrCoef])
def test_empty_process_matches_single_process(metric_class):
    """A process without any observations leaves the merged statistics unchanged."""

    seed_all(42)
    preds = torch.randn(100)
    target = torch.randn(100)

    single = metric_class()
    expected = single(preds, target)

    agg = _distributed_aggregate(
        metric_class,
        [preds[:0], preds[:50], preds[50:]],
        [target[:0], target[:50], target[50:]],
        num_outputs=1,
    )
    result = (
        _concordance_corrcoef_compute(*agg)
        if metric_class is ConcordanceCorrCoef
        else _pearson_corrcoef_compute(*agg)
    )
    assert torch.allclose(result, expected, equal_nan=True, atol=1e-4)


def test_all_empty_processes_return_nan():
    """When no process saw any data the coefficient is undefined and nan is returned without errors."""
    pearson = PearsonCorrCoef()
    concordance = ConcordanceCorrCoef()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        assert torch.isnan(pearson.compute()).all()
        assert torch.isnan(concordance.compute()).all()


@pytest.mark.parametrize("metric_class", [PearsonCorrCoef, ConcordanceCorrCoef])
def test_multioutput_constant_columns_match_single_process(metric_class):
    """Globally constant columns are nan in both modes, locally constant columns are merged correctly."""

    seed_all(42)
    num_outputs = 4
    preds = torch.randn(20, num_outputs)
    target = torch.randn(20, num_outputs)
    # column 1 is globally constant -> nan; column 2 is only constant within each process -> finite after merge
    target[:, 1] = 1.0
    target[:10, 2] = 2.0
    target[10:, 2] = 4.0

    single = metric_class(num_outputs=num_outputs)
    expected = single(preds, target)

    agg = _distributed_aggregate(
        metric_class, [preds[:10], preds[10:]], [target[:10], target[10:]], num_outputs=num_outputs
    )
    result = (
        _concordance_corrcoef_compute(*agg)
        if metric_class is ConcordanceCorrCoef
        else _pearson_corrcoef_compute(*agg)
    )
    assert torch.allclose(result, expected, equal_nan=True, atol=1e-4)
    # identical nan pattern
    assert torch.isnan(result).tolist() == torch.isnan(expected).tolist()
    # the globally constant column is nan, the locally constant one is not
    assert torch.isnan(result[1]) and torch.isfinite(result[2])


@pytest.mark.parametrize("metric_class", [PearsonCorrCoef, ConcordanceCorrCoef])
def test_large_sample_aggregation_accuracy(metric_class):
    """Aggregated statistics stay accurate (within 1e-4 relative error) for one million samples."""

    seed_all(42)
    n = 1_000_000
    preds = torch.randn(n)
    target = preds + 0.5 * torch.randn(n)

    single = metric_class()
    expected = single(preds, target)

    split = n // 4
    chunks = [(i * split, min((i + 1) * split, n)) for i in range(4)]
    agg = _distributed_aggregate(
        metric_class,
        [preds[i:j] for i, j in chunks],
        [target[i:j] for i, j in chunks],
        num_outputs=1,
    )
    result = (
        _concordance_corrcoef_compute(*agg)
        if metric_class is ConcordanceCorrCoef
        else _pearson_corrcoef_compute(*agg)
    )
    assert torch.allclose(result, expected, equal_nan=True, atol=1e-4)


def test_synchronized_state_size_is_sample_independent():
    """The synced state consists of a fixed number of scalars per output, independent of sample count."""
    small = PearsonCorrCoef()
    large = PearsonCorrCoef()
    small.update(torch.randn(4), torch.randn(4))
    large.update(torch.randn(1_000_000), torch.randn(1_000_000))

    small_state = small._defaults
    large_state = large._defaults
    assert set(small_state) == {"mean_x", "mean_y", "var_x", "var_y", "corr_xy", "n_total"}
    for name in small_state:
        assert small_state[name].shape == large_state[name].shape == (1,)
