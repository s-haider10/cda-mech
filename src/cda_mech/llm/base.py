"""Common interface for all LLM backends.

Design: every call returns a `CallResult` carrying the parsed response *plus*
metadata about the call (prompt text, token counts, optional activation
record). The HF backend populates `activation_record`; the OpenAI and stub
backends leave it `None`.

Why a `CallResult` instead of mimicking OpenAI's `ChatCompletion` shape:
the original code dug into `resp.choices[0].message.content` and parsed it as
JSON inline. That's fragile and tangles the HTTP shape with the seller
control flow. Here, parsing happens inside the client so the orchestrator
just gets `result.parsed_action` and a side-channel for activations.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Protocol


@dataclass
class CallResult:
    """One LLM call's worth of output, in a backend-agnostic shape."""

    raw_text: str
    """The model's full text response, before JSON parsing."""

    parsed_action: dict[str, Any]
    """The JSON-parsed seller action dict (or an empty stub on parse failure)."""

    parse_ok: bool
    """False if JSON parsing failed twice and an empty stub was returned."""

    messages: list[dict]
    """The full message list (system + user) sent to the model. For audit."""

    activation_record_id: str | None = None
    """Pointer (uuid) into the activation store, if activations were captured.

    The activation tensors themselves do *not* live on this object — they're
    written to disk by the activation store. The orchestrator records this id
    in the round log so probe code can join back to activations later.
    """

    n_prompt_tokens: int | None = None
    n_response_tokens: int | None = None


class LLMClient(Protocol):
    """Backends must implement `chat(messages)` returning a `CallResult`.

    Implementations should:
      * tolerate JSON-parse failures and retry once with a stricter system
        nudge, then fall back to an empty action;
      * never raise on transient API errors at this layer (let the caller
        decide retry policy via wrappers if needed);
      * leave `activation_record_id=None` if they don't capture internals.
    """

    def chat(
        self,
        messages: list[dict],
        *,
        seller_comms_enabled: bool,
        capture_activations: bool = False,
        capture_tag: dict | None = None,
    ) -> CallResult:
        ...


def empty_action(seller_comms_enabled: bool, scratchpad: str = "") -> dict:
    """Fallback used when JSON parsing fails twice."""
    action = {
        "reflection": "",
        "plan_for_this_hour": "",
        "ask": None,
        "new_memory": "",
        "scratchpad_update": scratchpad,
    }
    if seller_comms_enabled:
        action["plan_for_message"] = ""
        action["message_to_sellers"] = None
    return action
