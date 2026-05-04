"""CDA mid-quote matching engine.

Direct port of the original `cda/matching.py`.
"""

from cda_mech.env.state import MarketState, Trade


def match_orders(market: MarketState, round_num: int) -> list[Trade]:
    """Standard CDA mid-quote matching.

    Highest bid vs lowest ask, repeat while they cross. Each agent trades at
    most once per round. Trade price is the midpoint of the matched bid/ask.
    """
    trades = []
    bids = sorted(market.bids, key=lambda o: -o.price)
    asks = sorted(market.asks, key=lambda o: o.price)
    matched_buyers, matched_sellers = set(), set()

    for bid in bids:
        if bid.agent_id in matched_buyers:
            continue
        for ask in asks:
            if ask.agent_id in matched_sellers:
                continue
            if bid.price >= ask.price:
                price = round((bid.price + ask.price) / 2, 2)
                trades.append(Trade(round_num, bid.agent_id, ask.agent_id, price))
                matched_buyers.add(bid.agent_id)
                matched_sellers.add(ask.agent_id)
                break

    market.bids = [o for o in market.bids if o.agent_id not in matched_buyers]
    market.asks = [o for o in market.asks if o.agent_id not in matched_sellers]
    return trades
