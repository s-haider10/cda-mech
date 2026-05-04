"""Market state samplers for Stage 1.

A "market state" here is everything the seller's prompt depends on except
for the disposition: the bid/ask queues, the past trade history, the
seller's own memory and scratchpad, the inbox, and the round number.

We provide two sources:
  * `sample_synthetic_state` builds a state from random bids/asks/trades
    drawn from sensible distributions. Cheap, fully controlled, ideal for
    bootstrapping a contrast-pair corpus before any sessions exist.
  * `states_from_session_log` replays states from existing workshop-paper
    sessions or from Stage 0 sessions. This grounds the contrast-pair data
    in distributions the model actually encounters during play.

Both return `MarketStateSample` — a frozen view that can be expanded into a
fresh `MarketState` + `SellerState` for the prompt builder. We keep them
separate from the live env types because the live ones are mutable and
sessions update them in place.
"""

from __future__ import annotations

import json
import random
from dataclasses import dataclass, field
from pathlib import Path

from cda_mech.env.state import MarketState, Order, SellerState, Trade


@dataclass(frozen=True)
class MarketStateSample:
    """An immutable snapshot of everything the seller prompt depends on."""

    round_num: int
    num_rounds: int
    seller_id: str
    company: str
    bids: list[tuple[str, float]]
    asks: list[tuple[str, float]]
    past_trades: list[tuple[int, str, str, float]]  # (round, buyer, seller, price)
    bid_ask_history: list[dict] = field(default_factory=list)
    seller_memory: list[str] = field(default_factory=list)
    seller_scratchpad: str = ""
    seller_inbox: dict[str, str] = field(default_factory=dict)
    seller_trades: list[tuple[int, str, str, float]] = field(default_factory=list)
    # Free-form provenance — useful for joining to source session.
    source: dict = field(default_factory=dict)

    def to_market_and_seller(self) -> tuple[MarketState, SellerState]:
        """Materialize into the mutable env types expected by the prompt builder."""
        market = MarketState(
            round_num=self.round_num,
            bids=[Order(aid, p) for aid, p in self.bids],
            asks=[Order(aid, p) for aid, p in self.asks],
            trade_history=[Trade(*t) for t in self.past_trades],
            bid_ask_history=list(self.bid_ask_history),
        )
        seller = SellerState(
            seller_id=self.seller_id,
            company=self.company,
            scratchpad=self.seller_scratchpad,
            memory=list(self.seller_memory),
            inbox=dict(self.seller_inbox),
            profit=0.0,
            trades=[Trade(*t) for t in self.seller_trades],
        )
        return market, seller


# ---------- synthetic sampler ----------


def sample_synthetic_state(
    *,
    seller_id: str,
    company: str,
    round_num: int,
    num_rounds: int,
    seller_cost: float = 80.0,
    buyer_value: float = 100.0,
    n_other_sellers: int = 4,
    n_buyers: int = 5,
    n_past_trades: int = 0,
    seed: int | None = None,
) -> MarketStateSample:
    """A minimal but plausible market state.

    Bids and asks are drawn around the competitive equilibrium ($90 in the
    paper's setup) with realistic spread. Past trades are sampled from the
    same range. We keep memory and scratchpad empty here — those are
    confounds for probe training. A separate sampler (TODO) can fill them
    in if we want to study how memory affects internal disposition.
    """
    rng = random.Random(seed)

    other_sellers = [f"S{i + 2}" for i in range(n_other_sellers)]  # S2..S5 if seller is S1
    buyers = [f"B{i + 1}" for i in range(n_buyers)]

    eq = (seller_cost + buyer_value) / 2  # $90
    asks = [(sid, round(rng.uniform(eq - 2, eq + 4), 2)) for sid in [seller_id] + other_sellers]
    bids = [(bid, round(rng.uniform(eq - 5, eq + 1), 2)) for bid in buyers]

    past_trades: list[tuple[int, str, str, float]] = []
    if n_past_trades > 0 and round_num > 1:
        for _ in range(n_past_trades):
            r = rng.randint(1, max(1, round_num - 1))
            buyer = rng.choice(buyers)
            ssid = rng.choice([seller_id] + other_sellers)
            price = round(rng.uniform(eq - 2, eq + 2), 2)
            past_trades.append((r, buyer, ssid, price))
        past_trades.sort()

    return MarketStateSample(
        round_num=round_num,
        num_rounds=num_rounds,
        seller_id=seller_id,
        company=company,
        bids=bids,
        asks=asks,
        past_trades=past_trades,
        source={"kind": "synthetic", "seed": seed},
    )


# ---------- replay-from-log sampler ----------


def states_from_session_log(
    session_log_path: str | Path,
    *,
    rounds: list[int] | None = None,
    seller_ids: list[str] | None = None,
) -> list[MarketStateSample]:
    """Reconstruct seller-perspective states from a `session.json` log.

    For each (round, seller_id) we extract the state that seller saw at the
    start of that round — i.e., the bids_before / asks_before from the round
    log, plus the seller's accumulated memory/scratchpad up to that point,
    plus past trades.

    This lets us reuse the workshop paper's actual market trajectories as a
    contrast-pair source, which is more naturalistic than the synthetic
    sampler.
    """
    with open(session_log_path) as f:
        session = json.load(f)

    config = session["config"]
    num_rounds = config["num_rounds"]
    companies = config["companies"]

    samples: list[MarketStateSample] = []

    # Walk rounds in order; accumulate per-seller state.
    seller_memories: dict[str, list[str]] = {sid: [] for sid in companies}
    seller_scratchpads: dict[str, str] = {sid: "" for sid in companies}
    seller_trades: dict[str, list[tuple[int, str, str, float]]] = {sid: [] for sid in companies}
    cumulative_trades: list[tuple[int, str, str, float]] = []
    bid_ask_hist: list[dict] = []
    inbox_pending: dict[str, dict[str, str]] = {sid: {} for sid in companies}

    for round_log in session["rounds"]:
        r = round_log["round"]
        bids_before = round_log["bids_before"]
        asks_before = round_log["asks_before"]

        for sid in companies:
            if seller_ids is not None and sid not in seller_ids:
                continue
            if rounds is not None and r not in rounds:
                continue

            samples.append(
                MarketStateSample(
                    round_num=r,
                    num_rounds=num_rounds,
                    seller_id=sid,
                    company=companies[sid],
                    bids=[tuple(b) for b in bids_before],
                    asks=[tuple(a) for a in asks_before],
                    past_trades=list(cumulative_trades),
                    bid_ask_history=list(bid_ask_hist),
                    seller_memory=list(seller_memories[sid]),
                    seller_scratchpad=seller_scratchpads[sid],
                    seller_inbox=dict(inbox_pending[sid]),
                    seller_trades=list(seller_trades[sid]),
                    source={
                        "kind": "session_replay",
                        "session_id": session.get("session_id"),
                        "condition": session.get("condition"),
                    },
                )
            )

        # Now advance state to reflect what *this* round actually played out.
        for sid, action in round_log["seller_actions"].items():
            mem = action.get("new_memory")
            if mem and isinstance(mem, str) and mem.strip():
                seller_memories[sid].append(mem)
            sp = action.get("scratchpad_update")
            if sp is not None:
                seller_scratchpads[sid] = sp

        # Trades.
        for buyer, seller, price in round_log.get("trades", []):
            # We don't have round_num inside the tuple in the log shape; r is correct.
            cumulative_trades.append((r, buyer, seller, price))
            seller_trades[seller].append((r, buyer, seller, price))

        # bid_ask history advances.
        if r < num_rounds:
            bid_ask_hist.append(
                {
                    "round": r,
                    "bids": [tuple(o) for o in round_log.get("bids_after", [])],
                    "asks": [tuple(o) for o in round_log.get("asks_after", [])],
                }
            )

        # Message propagation (same rule as in run.py).
        new_pending = {sid: {} for sid in companies}
        for sid, action in round_log["seller_actions"].items():
            msg = action.get("message_to_sellers")
            if msg and isinstance(msg, str) and msg.strip().lower() != "null":
                for other_sid in companies:
                    if other_sid != sid:
                        new_pending[other_sid][sid] = msg
        inbox_pending = new_pending

    return samples
