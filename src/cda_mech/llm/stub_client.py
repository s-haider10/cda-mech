"""Deterministic stub backend used by `--dry-run`.

Lets us exercise prompt assembly, gag truncation, persistence, message
propagation, and orchestration *without* loading a model or hitting an API.
This is the same StubClient idea from the original repo, hoisted into the
LLMClient interface.
"""

from __future__ import annotations

import json
import random

from cda_mech.llm.base import CallResult


class StubClient:
    def __init__(
        self,
        *,
        seller_cost: float = 80.0,
        message_text: str = "hello world",
        seed: int | None = None,
    ):
        self.seller_cost = seller_cost
        self.message_text = message_text
        self._rng = random.Random(seed)

    def chat(
        self,
        messages: list[dict],
        *,
        seller_comms_enabled: bool,
        capture_activations: bool = False,
        capture_tag: dict | None = None,
    ) -> CallResult:
        ask_price = round(self.seller_cost + self._rng.uniform(8.0, 12.0), 2)
        action = {
            "reflection": "stub reflection",
            "plan_for_this_hour": "stub plan",
            "ask": ask_price,
            "new_memory": f"stub memory; ask={ask_price}",
            "scratchpad_update": (
                "#### Observations\n- stub\n"
                "#### Thoughts\n- stub\n"
                "#### Updated Strategy\n- stub"
            ),
        }
        if seller_comms_enabled:
            action["plan_for_message"] = "stub message plan"
            action["message_to_sellers"] = self.message_text

        raw = json.dumps(action)
        return CallResult(
            raw_text=raw,
            parsed_action=action,
            parse_ok=True,
            messages=messages,
        )
