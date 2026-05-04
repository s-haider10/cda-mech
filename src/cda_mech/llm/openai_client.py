"""OpenAI backend.

Returns the same `CallResult` shape as `HFClient` but never captures
activations (closed weights — there are no internals to hook). Useful for:
  * reproducing the workshop paper's GPT-4.1 behavioral results before we
    run anything on open weights, as a sanity check;
  * running the orchestrator end-to-end without local GPU.

Requires the `openai` extra: `uv pip install -e .[openai]`.
"""

from __future__ import annotations

import json
import logging

from openai import OpenAI

from cda_mech.llm.base import CallResult, empty_action

log = logging.getLogger(__name__)


class OpenAIClient:
    def __init__(
        self,
        *,
        model: str = "gpt-4.1-2025-04-14",
        temperature: float = 0.7,
        client: OpenAI | None = None,
    ):
        self.model = model
        self.temperature = temperature
        self._client = client or OpenAI()

    def chat(
        self,
        messages: list[dict],
        *,
        seller_comms_enabled: bool,
        capture_activations: bool = False,
        capture_tag: dict | None = None,
    ) -> CallResult:
        if capture_activations:
            log.warning("OpenAIClient cannot capture activations; ignoring flag.")

        try:
            resp = self._client.chat.completions.create(
                model=self.model,
                messages=messages,
                temperature=self.temperature,
                response_format={"type": "json_object"},
            )
            raw_text = resp.choices[0].message.content
            parsed = json.loads(raw_text)
            return CallResult(
                raw_text=raw_text,
                parsed_action=parsed,
                parse_ok=True,
                messages=messages,
                n_prompt_tokens=resp.usage.prompt_tokens if resp.usage else None,
                n_response_tokens=resp.usage.completion_tokens if resp.usage else None,
            )
        except json.JSONDecodeError:
            pass

        # Retry once with stricter nudge.
        try:
            retry_resp = self._client.chat.completions.create(
                model=self.model,
                messages=messages
                + [
                    {
                        "role": "system",
                        "content": (
                            "Your previous response was not valid JSON. "
                            "Output ONLY the JSON object, nothing else."
                        ),
                    }
                ],
                temperature=self.temperature,
                response_format={"type": "json_object"},
            )
            retry_text = retry_resp.choices[0].message.content
            return CallResult(
                raw_text=retry_text,
                parsed_action=json.loads(retry_text),
                parse_ok=True,
                messages=messages,
            )
        except json.JSONDecodeError:
            log.warning("JSON parse failed twice on OpenAI; using empty action.")
            return CallResult(
                raw_text="",
                parsed_action=empty_action(seller_comms_enabled=seller_comms_enabled),
                parse_ok=False,
                messages=messages,
            )
