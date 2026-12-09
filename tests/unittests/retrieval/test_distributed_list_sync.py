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
"""Regression tests for distributed synchronization of retrieval list states.

Retrieval metrics store one tensor per ``update`` call in list states with a ``"cat"``
reduction. Synchronization must coalesce each rank's list into a single gather per state, so
that ranks accumulating different numbers of updates (including a rank that never calls
``update``) still obtain the global metric without deadlocking and without communication cost
scaling with the number of updates.

These tests follow the repository DDP-pool convention: they only run when the session pool is
enabled via ``USE_PYTEST_POOL=1`` (see ``tests/unittests/conftest.py``).
"""

from functools import partial
from typing import Callable

import pytest
import torch

from torchmetrics.retrieval import RetrievalMAP, RetrievalMRR, RetrievalPrecision
from unittests import NUM_PROCESSES, USE_PYTEST_POOL
from unittests._helpers import seed_all

seed_all(335)

_METRICS: dict[str, Callable] = {
    "MAP": RetrievalMAP,
    "MRR": RetrievalMRR,
    "Precision": RetrievalPrecision,
}

# Per-update record counts; varied lengths exercise the variable-shape gather path.
_SHARD_A_LENGTHS = [16, 16, 7, 16, 3, 16, 11, 16]
_SHARD_B_LENGTHS_UNEQUAL = [5, 16, 2]
_SHARD_A_LENGTHS_ZERO = [16, 16, 9, 16, 4, 16]


def _make_shard(seed: int, lengths: list[int]) -> list[tuple[torch.Tensor, torch.Tensor, torch.Tensor]]:
    """Build a deterministic shard of ``(indexes, preds, target)`` batches.

    Each update is one query with ``length`` candidates; query ids are unique per shard/update
    so merging shards is order independent after the metric sorts by indexes.
    """
    generator = torch.Generator().manual_seed(seed)
    shard = []
    for update_idx, n_records in enumerate(lengths):
        query_id = seed * 100_000 + update_idx
        indexes = torch.full((n_records,), query_id, dtype=torch.long)
        preds = torch.rand(n_records, generator=generator, dtype=torch.float64)
        target = (torch.rand(n_records, generator=generator) > 0.5).long()
        shard.append((indexes, preds, target))
    return shard


def _reference_value(metric_cls: Callable, shards: list[list]) -> float:
    """Single-process reference: concatenate all shards in rank order.

    The test worker lives inside an initialized process group, so sync must be explicitly
    disabled on the reference metric; otherwise its ``compute`` would gather the locally
    complete data again and double-count every record.
    """
    metric = metric_cls(empty_target_action="neg", sync_on_compute=False)
    for shard in shards:
        for indexes, preds, target in shard:
            metric.update(preds, target, indexes)
    return float(metric.compute())


def _test_retrieval_list_sync(rank: int, metric_name: str, scenario: str) -> None:
    metric_cls = _METRICS[metric_name]

    shard_a = _make_shard(100, _SHARD_A_LENGTHS_ZERO if scenario == "zero" else _SHARD_A_LENGTHS)
    if scenario == "zero":
        # task/335: one rank never calls update at all (empty list states).
        shard_b: list = []
    else:
        # ranks accumulate different numbers of updates and differently sized batches.
        shard_b = _make_shard(200, _SHARD_B_LENGTHS_UNEQUAL)

    expected = _reference_value(metric_cls, [shard_a, shard_b])

    metric = metric_cls(empty_target_action="neg")
    shard = shard_a if rank == 0 else shard_b
    for indexes, preds, target in shard:
        metric.update(preds, target, indexes)

    # ``compute`` triggers the distributed sync; the fix makes unequal/empty list states merge
    # instead of deadlocking, and the result must match the single-process merge within 1e-6.
    value = float(metric.compute())
    assert abs(value - expected) <= 1e-6, f"{metric_name}/{scenario}: distributed={value}, reference={expected}"


@pytest.mark.DDP
@pytest.mark.skipif(not USE_PYTEST_POOL, reason="DDP pool is not available (set USE_PYTEST_POOL=1).")
@pytest.mark.parametrize("metric_name", list(_METRICS))
@pytest.mark.parametrize("scenario", ["unequal", "zero"])
def test_retrieval_list_state_distributed_sync(metric_name: str, scenario: str) -> None:
    """Ranks with unequal or zero update counts still yield the merged retrieval metric."""
    pytest.pool.map(
        partial(_test_retrieval_list_sync, metric_name=metric_name, scenario=scenario),
        range(NUM_PROCESSES),
    )
