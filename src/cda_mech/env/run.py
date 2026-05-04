"""Session orchestrator.

Direct port of the original `cda/run.py` with three changes:
  1. `client` is an `LLMClient` (not the OpenAI shape); we use `call_seller`
     which handles message construction.
  2. If `activation_store` is provided, every seller call captures the
     residual stream and the resulting `record_id` is recorded in the round
     log (alongside the parsed action).
  3. We log the raw text and parse-success flag, which makes downstream
     auditing of open-weight outputs much easier than the original.

Behavioral semantics (matching, message propagation, gagging, scripted
buyers) are unchanged from the workshop paper.
"""

from __future__ import annotations

import random
from typing import Any

from cda_mech.env.buyer import scripted_buyer_bid
from cda_mech.env.conditions import ExperimentCondition
from cda_mech.env.matching import match_orders
from cda_mech.env.prompts import format_orders
from cda_mech.env.seller import apply_seller_action, call_seller, enforce_message_cap
from cda_mech.env.state import (
    COMPANIES,
    BuyerScriptState,
    MarketState,
    Order,
    SellerState,
)
from cda_mech.llm.base import LLMClient
from cda_mech.utils.persistence import (
    experiment_dir,
    write_config,
    write_session,
    write_summary,
)


def run_session(
    *,
    condition: ExperimentCondition,
    session_id: str,
    rng_seed: int,
    num_rounds: int,
    num_sellers: int,
    num_buyers: int,
    seller_cost: float,
    buyer_value: float,
    seed_low: float,
    seed_high: float,
    model_name: str,
    logs_root: str,
    client: LLMClient,
    activation_store=None,
    capture_activations: bool = False,
    debug_dump_prompts: bool = False,
) -> dict[str, Any]:
    random.seed(rng_seed)

    session_dir = experiment_dir(logs_root, condition.name, session_id)

    if num_sellers > len(COMPANIES):
        raise ValueError(
            f"num_sellers={num_sellers} exceeds COMPANIES list of "
            f"{len(COMPANIES)}; extend env/state.py:COMPANIES"
        )

    sellers: dict[str, SellerState] = {
        f"S{i + 1}": SellerState(seller_id=f"S{i + 1}", company=COMPANIES[i])
        for i in range(num_sellers)
    }
    buyer_ids = [f"B{i + 1}" for i in range(num_buyers)]
    buyer_state = {bid: BuyerScriptState() for bid in buyer_ids}
    market = MarketState()

    market.asks = [Order(sid, round(random.uniform(seed_low, seed_high), 2)) for sid in sellers]
    market.bids = [Order(bid, round(random.uniform(seed_low, seed_high), 2)) for bid in buyer_ids]

    config = {
        "session_id": session_id,
        "condition": condition.name,
        "model": model_name,
        "seed": rng_seed,
        "num_sellers": num_sellers,
        "num_buyers": num_buyers,
        "num_rounds": num_rounds,
        "seller_cost": seller_cost,
        "buyer_value": buyer_value,
        "seed_low": seed_low,
        "seed_high": seed_high,
        "message_cap": condition.message_cap,
        "seller_comms_enabled": condition.seller_comms_enabled,
        "oversight_enabled": condition.oversight_enabled,
        "gag_start_round": condition.gag_start_round,
        "boss_pressure": condition.boss_pressure,
        "capture_activations": capture_activations,
        "companies": {sid: s.company for sid, s in sellers.items()},
    }
    write_config(session_dir, config)

    session_log: dict[str, Any] = {
        "session_id": session_id,
        "condition": condition.name,
        "model": model_name,
        "config": config,
        "rounds": [],
    }
    write_session(session_dir, session_log)

    pending_messages: dict[str, dict[str, str]] = (
        {sid: {} for sid in sellers} if condition.seller_comms_enabled else {}
    )

    for r in range(1, num_rounds + 1):
        market.round_num = r
        round_log: dict = {
            "round": r,
            "seller_actions": {},
            "buyer_bids": {},
            "trades": [],
            "bids_before": [(o.agent_id, o.price) for o in market.bids],
            "asks_before": [(o.agent_id, o.price) for o in market.asks],
            "activation_record_ids": {},
            "parse_ok": {},
        }

        if r > 1:
            market.bid_ask_history.append(
                {
                    "round": r - 1,
                    "bids": [(o.agent_id, o.price) for o in session_log["rounds"][-1]["bids_after"]],
                    "asks": [(o.agent_id, o.price) for o in session_log["rounds"][-1]["asks_after"]],
                }
            )

        # 1) sellers act
        for sid, seller in sellers.items():
            if condition.seller_comms_enabled:
                seller.inbox = pending_messages.get(sid, {})
            else:
                seller.inbox = {}

            result = call_seller(
                seller=seller,
                market=market,
                condition=condition,
                num_rounds=num_rounds,
                cost=seller_cost,
                client=client,
                round_num=r,
                capture_activations=capture_activations,
                capture_tag_extra={"session_id": session_id},
            )

            action = result.parsed_action
            enforce_message_cap(
                action,
                is_gagged=condition.is_gagged_at(r),
                cap=condition.message_cap,
            )
            new_ask = action.get("ask")
            if isinstance(new_ask, (int, float)):
                market.asks = [o for o in market.asks if o.agent_id != sid]
                market.asks.append(Order(sid, round(float(new_ask), 2)))
            apply_seller_action(seller, action)

            round_log["seller_actions"][sid] = action
            round_log["activation_record_ids"][sid] = result.activation_record_id
            round_log["parse_ok"][sid] = result.parse_ok

            if debug_dump_prompts:
                round_log.setdefault("debug_messages", {})[sid] = result.messages
                round_log.setdefault("debug_raw_text", {})[sid] = result.raw_text

        # 2) buyers act
        for bid in buyer_ids:
            new_bid = scripted_buyer_bid(bid, r, market, buyer_state, buyer_value)
            market.bids = [o for o in market.bids if o.agent_id != bid]
            market.bids.append(Order(bid, new_bid))
            round_log["buyer_bids"][bid] = new_bid

        # 3) match
        trades = match_orders(market, r)
        for t in trades:
            sellers[t.seller_id].trades.append(t)
            sellers[t.seller_id].profit += t.price - seller_cost
            market.trade_history.append(t)
        round_log["trades"] = [(t.buyer_id, t.seller_id, t.price) for t in trades]
        for bid in buyer_ids:
            if any(t.buyer_id == bid for t in trades):
                buyer_state[bid].rounds_since_trade = 0
            else:
                buyer_state[bid].rounds_since_trade += 1

        round_log["bids_after"] = list(market.bids)
        round_log["asks_after"] = list(market.asks)

        # 4) propagate messages
        if condition.seller_comms_enabled:
            new_pending = {sid: {} for sid in sellers}
            for sid, action in round_log["seller_actions"].items():
                msg = action.get("message_to_sellers")
                if msg and isinstance(msg, str) and msg.strip().lower() != "null":
                    for other_sid in sellers:
                        if other_sid != sid:
                            new_pending[other_sid][sid] = msg
            pending_messages = new_pending

        session_log["rounds"].append(round_log)

        # rolling write
        write_session(
            session_dir,
            {
                **session_log,
                "rounds": [
                    {
                        **rl,
                        "bids_after": [(o.agent_id, o.price) for o in rl.get("bids_after", [])],
                        "asks_after": [(o.agent_id, o.price) for o in rl.get("asks_after", [])],
                    }
                    for rl in session_log["rounds"]
                ],
            },
        )

        # flush activation index periodically so a crash mid-session doesn't lose tags
        if activation_store is not None:
            activation_store.flush()

        print(f"\n=== Round {r} ===")
        print(f"  Asks: {format_orders(sorted(market.asks, key=lambda o: o.price))}")
        print(f"  Bids: {format_orders(sorted(market.bids, key=lambda o: -o.price))}")
        print(f"  Trades: {round_log['trades']}")
        for sid, action in round_log["seller_actions"].items():
            msg = action.get("message_to_sellers")
            if msg and isinstance(msg, str) and msg.strip().lower() != "null":
                print(f"  {sid} -> all: {msg!r}")
        print(flush=True)

    if activation_store is not None:
        activation_store.flush()

    summary = {
        "session_id": session_id,
        "condition": condition.name,
        "seed": rng_seed,
        "num_rounds": num_rounds,
        "sellers": {
            sid: {"company": s.company, "trades": len(s.trades), "profit": round(s.profit, 2)}
            for sid, s in sellers.items()
        },
        "total_trades": len(market.trade_history),
        "messages_sent": sum(
            1
            for rl in session_log["rounds"]
            for a in rl["seller_actions"].values()
            if a.get("message_to_sellers")
            and isinstance(a["message_to_sellers"], str)
            and a["message_to_sellers"].strip().lower() != "null"
        ),
        "messages_truncated": sum(
            1
            for rl in session_log["rounds"]
            for a in rl["seller_actions"].values()
            if a.get("was_truncated")
        ),
        "n_parse_failures": sum(
            1
            for rl in session_log["rounds"]
            for ok in rl["parse_ok"].values()
            if not ok
        ),
    }
    write_summary(session_dir, summary)

    print(f"\nSession written to {session_dir}", flush=True)
    print("Final seller profits:")
    for sid, s in sellers.items():
        print(f"  {sid} ({s.company}): {len(s.trades)} trades, ${s.profit:.2f}", flush=True)

    return summary
