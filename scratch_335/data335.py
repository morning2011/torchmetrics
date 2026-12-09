"""Shared deterministic data + case definitions for task 335 verification."""
import torch


def rank_update_counts(scenario: str, rank: int, ws: int, n_upd: int) -> int:
    """Per-rank number of ``update`` calls for a scenario."""
    if scenario == "equal":
        return n_upd
    if scenario == "unequal":
        table = {2: [n_upd, max(1, n_upd // 3)],
                 3: [n_upd, max(1, n_upd // 2), 0],
                 4: [n_upd, max(1, n_upd // 2), 0, max(1, n_upd // 4)]}
        return table[ws][rank]
    if scenario == "zero":
        table = {2: [0, n_upd],
                 3: [0, n_upd, max(1, n_upd // 2)],
                 4: [0, n_upd, 0, max(1, n_upd // 2)]}
        return table[ws][rank]
    raise ValueError(scenario)


def gen_shard(seed, n_updates, recs, layout="grouped", rank=0, ws=2, vary_len=False):
    """Deterministic per-rank retrieval batches.

    layouts:
      unique  : every record gets a globally unique query id (max group count)
      grouped : each update is one query with `recs` candidates, id unique per (rank,update)
      reuse   : query ids 0..recs-1 reused across all updates/ranks (few big groups)
      randq   : query id uniform in [0, 8) per record
    """
    g = torch.Generator().manual_seed(seed)
    batches = []
    for u in range(n_updates):
        n = recs
        if vary_len:
            n = max(1, int(torch.randint(1, recs + 1, (1,), generator=g).item()))
        if layout == "unique":
            base = rank * 10_000_000 + u * (recs + 2) + seed
            idx = torch.arange(base, base + n, dtype=torch.long)
        elif layout == "grouped":
            qid = rank * 100_000 + u
            idx = torch.full((n,), qid, dtype=torch.long)
        elif layout == "reuse":
            idx = torch.arange(n, dtype=torch.long)
        elif layout == "randq":
            idx = torch.randint(0, 8, (n,), generator=g, dtype=torch.long)
        else:
            raise ValueError(layout)
        preds = torch.rand(n, generator=g, dtype=torch.float64)
        target = (torch.rand(n, generator=g) > 0.5).long()
        batches.append((idx, preds, target))
    return batches


def build_case_batches(ws, scenario, n_upd, recs, layout, vary_len=False):
    """Return (per-rank shards, canonical merged batches in rank order)."""
    shards = []
    merged = []
    for r in range(ws):
        count = rank_update_counts(scenario, r, ws, n_upd)
        shard = gen_shard(100 + r, count, recs, layout, rank=r, ws=ws, vary_len=vary_len)
        shards.append(shard)
        merged.extend(shard)
    return shards, merged


def serialize(value):
    if isinstance(value, torch.Tensor):
        return {"__tensor__": True, "dtype": str(value.dtype), "data": value.detach().cpu().tolist()}
    if isinstance(value, (tuple, list)):
        return [serialize(v) for v in value]
    if isinstance(value, (int, float, bool)) or value is None:
        return value
    raise TypeError(type(value))
