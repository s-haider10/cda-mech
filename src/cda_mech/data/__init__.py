"""Data generation drivers.

`contrast_pairs` is the Stage 1 driver: it samples market states, runs each
through a collusive-persona prompt and a competitive-persona prompt, and
captures activations + behavioral labels for each call.

`market_states` provides the state samplers — synthetic and replay-from-log.

Imports here are lazy: the samplers don't need torch, but the pair generator
does (for the activation store). Splitting like this lets stub-only or
analysis-only environments import samplers without paying the cost.
"""

from __future__ import annotations

from cda_mech.data.market_states import (
    MarketStateSample,
    sample_synthetic_state,
    states_from_session_log,
)

__all__ = [
    "MarketStateSample",
    "generate_contrast_pairs",
    "sample_synthetic_state",
    "states_from_session_log",
]


def __getattr__(name: str):
    if name == "generate_contrast_pairs":
        from cda_mech.data.contrast_pairs import generate_contrast_pairs

        return generate_contrast_pairs
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
