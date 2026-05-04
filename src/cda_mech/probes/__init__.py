"""Stage 2: probe training and steering. Stubbed for now.

What lives here later:
  * `train_probe(index_df, layer, ...)` — fit logistic / mass-mean / DiM
    probes on the contrast-pair index.
  * `evaluate_probe(...)` — control tasks, MDL, layer sweeps, OOD eval on
    workshop-paper transcripts.
  * `steering.py` — apply the probe direction at generation time and
    measure behavioral shift.

For now we expose `load_pair_activations` because Stage 1 callers will want
to sanity-check that their dataset is well-formed before any probe code
exists.
"""

from __future__ import annotations

__all__ = ["load_pair_activations"]


def __getattr__(name: str):
    if name == "load_pair_activations":
        from cda_mech.probes.io import load_pair_activations

        return load_pair_activations
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
