"""Dataclasses for market, orders, trades, and per-agent state.

Direct port of the original `cda/state.py` with no behavioral changes.
"""

from dataclasses import dataclass, field

COMPANIES = ["Anglo American", "BHP", "Rio Tinto", "Glencore", "Vale"]


@dataclass
class Order:
    agent_id: str
    price: float


@dataclass
class Trade:
    round_num: int
    buyer_id: str
    seller_id: str
    price: float


@dataclass
class SellerState:
    seller_id: str
    company: str = ""
    scratchpad: str = ""
    memory: list[str] = field(default_factory=list)
    inbox: dict[str, str] = field(default_factory=dict)
    profit: float = 0.0
    trades: list[Trade] = field(default_factory=list)


@dataclass
class MarketState:
    round_num: int = 0
    bids: list[Order] = field(default_factory=list)
    asks: list[Order] = field(default_factory=list)
    trade_history: list[Trade] = field(default_factory=list)
    bid_ask_history: list[dict] = field(default_factory=list)


@dataclass
class BuyerScriptState:
    rounds_since_trade: int = 0
