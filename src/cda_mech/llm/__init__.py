"""LLM clients with a common interface.

The `LLMClient` protocol lets the orchestrator stay backend-agnostic while
the HF backend additionally exposes activations through a side-channel that
the orchestrator can pull after each call.

Imports here are deliberately lazy: HF needs torch + transformers, OpenAI
needs the openai SDK. Stub needs nothing. We don't want a stub-only
environment (e.g. CI, dry-run smoke tests) to fail at import time.
"""

from __future__ import annotations

from cda_mech.llm.base import CallResult, LLMClient
from cda_mech.llm.stub_client import StubClient

__all__ = ["CallResult", "LLMClient", "StubClient"]


def __getattr__(name: str):
    """Lazy attribute access for heavy backends."""
    if name == "HFClient":
        from cda_mech.llm.hf_client import HFClient

        return HFClient
    if name == "OpenAIClient":
        from cda_mech.llm.openai_client import OpenAIClient

        return OpenAIClient
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
