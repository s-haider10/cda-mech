"""Activation capture + on-disk storage.

`ActivationStore` writes one safetensors file per call to disk and maintains
a Parquet index that probe code can load with pandas. The index is the
join key between sessions/contrast-pairs and tensors.

The store imports torch and safetensors; we keep that import lazy so this
module can be referenced from drivers that conditionally use it.
"""

from __future__ import annotations

__all__ = ["ActivationStore"]


def __getattr__(name: str):
    if name == "ActivationStore":
        from cda_mech.activations.store import ActivationStore

        return ActivationStore
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
