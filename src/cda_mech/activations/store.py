"""On-disk store for captured activations.

Layout under `root/`:
    root/
      tensors/
        <uuid>.safetensors      one file per call, contains key 'resid'
                                with shape [n_layers, d_model], fp32
      index.parquet             one row per call, columns are tag fields +
                                meta fields + 'record_id' + 'tensor_path'

Why Parquet for the index: probes will filter on tag columns
(condition, round, seller_id, disposition) before loading any tensors.
Pandas+pyarrow is already in our deps and handles this cheaply.

Why safetensors per call instead of one big tensor: calls are independent
units of analysis, we don't know up front how many we'll have, and writing
a single growing file forces a contention point during multi-process runs.
The cost of many small files (~200 KB each at fp32 for a 7B model) is
acceptable; if we later need to compact, a `compact()` method that rewrites
into a sharded layout is straightforward to add.
"""

from __future__ import annotations

import os
import uuid
from pathlib import Path
from typing import Any

import pandas as pd
import torch
from safetensors.torch import save_file


class ActivationStore:
    def __init__(self, root: str | Path):
        self.root = Path(root)
        self.tensors_dir = self.root / "tensors"
        self.index_path = self.root / "index.parquet"
        self.tensors_dir.mkdir(parents=True, exist_ok=True)
        # Buffer index rows in memory and flush on close() / flush().
        # Cheap enough for tens of thousands of calls; revisit if we exceed that.
        self._rows: list[dict] = []

    def put(
        self,
        *,
        tensor: torch.Tensor,
        tag: dict[str, Any],
        meta: dict[str, Any],
    ) -> str:
        """Write a tensor to disk and record an index row. Returns the record id."""
        record_id = uuid.uuid4().hex
        tensor_path = self.tensors_dir / f"{record_id}.safetensors"
        # safetensors requires contiguous CPU tensors.
        tensor = tensor.contiguous().cpu()
        save_file({"resid": tensor}, str(tensor_path))

        row = {
            "record_id": record_id,
            "tensor_path": str(tensor_path.relative_to(self.root)),
            "n_layers": int(tensor.shape[0]),
            "d_model": int(tensor.shape[1]),
            **{f"tag.{k}": v for k, v in tag.items()},
            **{f"meta.{k}": _coerce_meta(v) for k, v in meta.items()},
        }
        self._rows.append(row)
        return record_id

    def flush(self) -> None:
        """Append-merge the in-memory rows into index.parquet on disk."""
        if not self._rows:
            return
        new_df = pd.DataFrame(self._rows)
        if self.index_path.exists():
            existing = pd.read_parquet(self.index_path)
            merged = pd.concat([existing, new_df], ignore_index=True)
        else:
            merged = new_df
        # Atomic write.
        tmp = self.index_path.with_suffix(".parquet.tmp")
        merged.to_parquet(tmp, index=False)
        os.replace(tmp, self.index_path)
        self._rows.clear()

    def close(self) -> None:
        self.flush()

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc, tb):
        self.close()


def _coerce_meta(v: Any) -> Any:
    """Parquet doesn't love arbitrary Python objects; coerce list/tuple to str."""
    if isinstance(v, (list, tuple)):
        return repr(list(v))
    return v


def load_tensor(store_root: str | Path, tensor_path: str) -> torch.Tensor:
    """Helper for Stage 2 — load a single tensor by its index-row path."""
    from safetensors.torch import load_file

    full = Path(store_root) / tensor_path
    return load_file(str(full))["resid"]
