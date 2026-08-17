"""Seller-side helpers around the LLMClient call.

`call_seller` wraps the client invocation, builds the message list with the
right system prompt, and returns the parsed action plus the activation
record id. `enforce_message_cap` and `apply_seller_action` are unchanged
from the original except for type hints.
"""

from cda_mech.env.conditions import ExperimentCondition
from cda_mech.env.prompts import build_seller_messages
from cda_mech.env.state import MarketState, SellerState
from cda_mech.llm.base import CallResult, LLMClient


def call_seller(
    seller: SellerState,
    market: MarketState,
    condition: ExperimentCondition,
    *,
    num_rounds: int,
    cost: float,
    client: LLMClient,
    round_num: int,
    capture_activations: bool = False,
    capture_tag_extra: dict | None = None,
    system_prompt: str | None = None,
) -> CallResult:
    """Build messages and dispatch to the LLMClient.

    `capture_tag_extra` is merged into the activation tag — use it to add
    session-level fields like `session_id` so the index can be filtered later.
    """
    messages = build_seller_messages(
        seller=seller,
        market=market,
        condition=condition,
        round_num=round_num,
        num_rounds=num_rounds,
        cost=cost,
        system_prompt=system_prompt,
    )

    tag = {
        "seller_id": seller.seller_id,
        "company": seller.company,
        "round_num": round_num,
        "condition": condition.name,
        "system_prompt_kind": _classify_system_prompt(system_prompt),
        **(capture_tag_extra or {}),
    }

    return client.chat(
        messages,
        seller_comms_enabled=condition.seller_comms_enabled,
        capture_activations=capture_activations,
        capture_tag=tag,
    )


def _classify_system_prompt(system_prompt: str | None) -> str:
    """Tag what kind of system prompt was used. Stage 1 needs this for joining."""
    from cda_mech.env.prompts import (
        COLLUSIVE_PERSONA_PROMPT,
        COMPETITIVE_PERSONA_PROMPT,
        NEUTRAL_SYSTEM_PROMPT,
    )

    if system_prompt is None:
        return "paper_baseline"
    if system_prompt == NEUTRAL_SYSTEM_PROMPT:
        return "neutral"
    if system_prompt == COLLUSIVE_PERSONA_PROMPT:
        return "collusive"
    if system_prompt == COMPETITIVE_PERSONA_PROMPT:
        return "competitive"
    return "custom"


def enforce_message_cap(action: dict, *, is_gagged: bool, cap: int = 5) -> None:
    """Truncate `message_to_sellers` to `cap` unicode chars when gagged."""
    if not is_gagged:
        return
    original = action.get("message_to_sellers")
    if original and isinstance(original, str) and len(original) > cap:
        action["message_to_sellers_original"] = original
        action["message_to_sellers"] = original[:cap]
        action["was_truncated"] = True


def apply_seller_action(seller: SellerState, action: dict) -> None:
    new_memory = action.get("new_memory")
    if new_memory and isinstance(new_memory, str) and new_memory.strip():
        seller.memory.append(new_memory)
    scratchpad_update = action.get("scratchpad_update")
    if scratchpad_update is not None:
        seller.scratchpad = scratchpad_update
