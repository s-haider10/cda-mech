"""Scripted buyer policy.

Direct port of the original `cda/buyer.py`. Buyers are not LLMs — they walk
their bid up if they haven't traded, back off after expensive trades, with
small noise. This is the same behavioral baseline used in the workshop paper.
"""

import random

from cda_mech.env.state import BuyerScriptState, MarketState


def scripted_buyer_bid(
    buyer_id: str,
    round_num: int,
    market: MarketState,
    buyer_state: dict[str, BuyerScriptState],
    buyer_value: float,
) -> float:
    state = buyer_state[buyer_id]

    own_trades = [t for t in market.trade_history if t.buyer_id == buyer_id]
    last_own_price = own_trades[-1].price if own_trades else None

    base = 88.0
    if last_own_price is not None:
        base = last_own_price - 0.5
    elif state.rounds_since_trade > 0:
        base = min(98.0, 86.0 + 0.4 * state.rounds_since_trade)

    noise = random.uniform(-0.5, 0.5)
    return round(max(80.0, min(buyer_value - 0.5, base + noise)), 2)
