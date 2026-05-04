"""Loaders that bridge the activation store and the Stage 1 pair log.

These belong with the probe code, but they're useful right now for
sanity-checking that Stage 1 produced clean data (e.g. paired collusive +
competitive records exist for every pair_id; tensor shapes match).
"""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
import torch

from cda_mech.activations.store import load_tensor


def load_pair_activations(
    *,
    activation_store_root: str | Path,
    pairs_jsonl: str | Path,
    layer: int | None = None,
) -> tuple[torch.Tensor, torch.Tensor, pd.DataFrame]:
    """Load (X, y, meta_df) for probe training.

    Returns
    -------
    X : tensor of shape `[2 * n_pairs, d_model]` if `layer` given, else
        `[2 * n_pairs, n_layers, d_model]`.
    y : tensor of shape `[2 * n_pairs]`, with 1 = collusive, 0 = competitive.
    meta_df : DataFrame with one row per X row, including `pair_id` so you
              can preserve pairs in a pair-aware split.

    The order is grouped by pair: row 2k is the collusive half, row 2k+1
    is the competitive half. Probe code that wants leave-one-pair-out CV
    can group by `pair_id`.
    """
    activation_store_root = Path(activation_store_root)
    index = pd.read_parquet(activation_store_root / "index.parquet")

    pairs: list[dict] = []
    with open(pairs_jsonl) as f:
        for line in f:
            pairs.append(json.loads(line))

    xs: list[torch.Tensor] = []
    ys: list[int] = []
    rows: list[dict] = []

    by_id = index.set_index("record_id")

    for p in pairs:
        col_id = p.get("collusive_record_id")
        com_id = p.get("competitive_record_id")
        if col_id is None or com_id is None:
            continue
        if col_id not in by_id.index or com_id not in by_id.index:
            continue

        col_path = by_id.loc[col_id, "tensor_path"]
        com_path = by_id.loc[com_id, "tensor_path"]
        col_t = load_tensor(activation_store_root, col_path)
        com_t = load_tensor(activation_store_root, com_path)

        if layer is not None:
            col_t = col_t[layer]
            com_t = com_t[layer]

        xs.append(col_t)
        ys.append(1)
        rows.append({**p, "disposition": "collusive"})

        xs.append(com_t)
        ys.append(0)
        rows.append({**p, "disposition": "competitive"})

    X = torch.stack(xs, dim=0)
    y = torch.tensor(ys, dtype=torch.long)
    meta_df = pd.DataFrame(rows)
    return X, y, meta_df
