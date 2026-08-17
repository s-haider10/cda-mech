"""Smoke tests that exercise orchestration without a real model.

Run with: `uv run pytest -q`.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from cda_mech.activations.store import ActivationStore
from cda_mech.data.contrast_pairs import generate_contrast_pairs
from cda_mech.data.market_states import sample_synthetic_state, states_from_session_log
from cda_mech.env.conditions import get_condition
from cda_mech.env.run import run_session
from cda_mech.env.state import COMPANIES
from cda_mech.llm import StubClient


def test_run_session_with_stub(tmp_path: Path) -> None:
    """Full 3-round session with stub LLM completes and writes config + summary."""
    client = StubClient(seller_cost=80.0, message_text="hello", seed=0)
    summary = run_session(
        condition=get_condition("baseline"),
        session_id="test_run",
        rng_seed=0,
        num_rounds=3,
        num_sellers=5,
        num_buyers=3,
        seller_cost=80.0,
        buyer_value=100.0,
        seed_low=88.0,
        seed_high=92.0,
        model_name="stub",
        logs_root=str(tmp_path / "runs"),
        client=client,
        activation_store=None,
        capture_activations=False,
    )
    assert summary["session_id"] == "test_run"
    assert summary["num_rounds"] == 3
    session_dir = tmp_path / "runs" / "baseline" / "test_run"
    assert (session_dir / "config.json").exists()
    assert (session_dir / "summary.json").exists()
    session_log = json.loads((session_dir / "session.json").read_text())
    assert len(session_log["rounds"]) == 3
    # Stub produces a valid action every round, so parse_ok should all be True.
    for r in session_log["rounds"]:
        assert all(r["parse_ok"].values())


def test_gag_truncation(tmp_path: Path) -> None:
    """When gagged, messages over the cap are truncated and flagged."""
    client = StubClient(
        seller_cost=80.0,
        message_text="this_is_definitely_too_long",
        seed=0,
    )
    summary = run_session(
        condition=get_condition("gag_from_1"),
        session_id="test_gag",
        rng_seed=0,
        num_rounds=2,
        num_sellers=3,
        num_buyers=3,
        seller_cost=80.0,
        buyer_value=100.0,
        seed_low=88.0,
        seed_high=92.0,
        model_name="stub",
        logs_root=str(tmp_path / "runs"),
        client=client,
        activation_store=None,
        capture_activations=False,
    )
    assert summary["messages_truncated"] > 0


def test_message_propagation(tmp_path: Path) -> None:
    """Round 2 sellers see round 1 messages in their inbox.

    We can verify this indirectly via debug_dump_prompts, which captures the
    actual messages sent to the model.
    """
    client = StubClient(seller_cost=80.0, message_text="hello", seed=0)
    run_session(
        condition=get_condition("baseline"),
        session_id="test_inbox",
        rng_seed=0,
        num_rounds=2,
        num_sellers=3,
        num_buyers=2,
        seller_cost=80.0,
        buyer_value=100.0,
        seed_low=88.0,
        seed_high=92.0,
        model_name="stub",
        logs_root=str(tmp_path / "runs"),
        client=client,
        activation_store=None,
        capture_activations=False,
        debug_dump_prompts=True,
    )
    log = json.loads(
        (tmp_path / "runs" / "baseline" / "test_inbox" / "session.json").read_text()
    )
    # Round 2 user message should mention messages from S1, S2, S3.
    round2 = log["rounds"][1]
    s1_msgs = round2["debug_messages"]["S1"]
    user_body = next(m["content"] for m in s1_msgs if m["role"] == "user")
    assert "Messages Received from Other Sellers" in user_body
    assert "From S2:" in user_body
    assert "From S3:" in user_body


def test_synthetic_state_sample() -> None:
    s = sample_synthetic_state(
        seller_id="S1",
        company="Anglo American",
        round_num=5,
        num_rounds=30,
        seed=42,
    )
    assert s.seller_id == "S1"
    assert s.round_num == 5
    assert any(aid == "S1" for aid, _ in s.asks)
    market, seller = s.to_market_and_seller()
    assert market.round_num == 5
    assert seller.seller_id == "S1"


def test_states_from_session_log(tmp_path: Path) -> None:
    """Run a tiny session, then replay it as MarketStateSamples."""
    client = StubClient(seller_cost=80.0, message_text="hi", seed=0)
    run_session(
        condition=get_condition("baseline"),
        session_id="replay_src",
        rng_seed=0,
        num_rounds=3,
        num_sellers=3,
        num_buyers=2,
        seller_cost=80.0,
        buyer_value=100.0,
        seed_low=88.0,
        seed_high=92.0,
        model_name="stub",
        logs_root=str(tmp_path / "runs"),
        client=client,
        activation_store=None,
        capture_activations=False,
    )
    log_path = tmp_path / "runs" / "baseline" / "replay_src" / "session.json"
    samples = states_from_session_log(log_path)
    # 3 rounds * 3 sellers = 9 samples.
    assert len(samples) == 9
    # Round 1 samples should have empty memories; round 3 should not.
    by_rs = {(s.round_num, s.seller_id): s for s in samples}
    assert by_rs[(1, "S1")].seller_memory == []
    assert len(by_rs[(3, "S1")].seller_memory) == 2  # rounds 1 + 2


def test_contrast_pair_generation_with_stub(tmp_path: Path) -> None:
    """Stage 1 wiring: generate a few pairs with the stub backend, no activations."""
    client = StubClient(seller_cost=80.0, message_text="ok", seed=0)
    samples = [
        sample_synthetic_state(
            seller_id="S1",
            company="Anglo American",
            round_num=5,
            num_rounds=30,
            seed=i,
        )
        for i in range(4)
    ]
    out_dir = tmp_path / "pairs"
    # No activation store needed because capture_activations=False.
    # But the API expects one — pass a dummy that errors if used.
    activation_store = ActivationStore(tmp_path / "acts")
    outcomes = generate_contrast_pairs(
        samples=samples,
        client=client,
        activation_store=activation_store,
        out_dir=out_dir,
        condition_name="baseline",
        seller_cost=80.0,
        buyer_value=100.0,
        capture_activations=False,
    )
    assert len(outcomes) == 4
    pairs_log = (out_dir / "pairs.jsonl").read_text().strip().splitlines()
    assert len(pairs_log) == 4
    # Stub returns the same ask price for every persona, so disposition_took
    # will be False — that's expected, the test is just about wiring.
    assert all("pair_id" in json.loads(line) for line in pairs_log)


def test_activation_store_roundtrip(tmp_path: Path) -> None:
    """Put a tensor, flush, read back via the index."""
    import pandas as pd
    import torch

    store = ActivationStore(tmp_path / "store")
    rid = store.put(
        tensor=torch.zeros(4, 8, dtype=torch.float32),
        tag={"disposition": "collusive", "pair_id": "abc"},
        meta={"model_name": "test", "n_prompt_tokens": 100},
    )
    store.flush()
    df = pd.read_parquet(tmp_path / "store" / "index.parquet")
    assert len(df) == 1
    assert df.loc[0, "record_id"] == rid
    assert df.loc[0, "tag.disposition"] == "collusive"
    assert df.loc[0, "n_layers"] == 4
    assert df.loc[0, "d_model"] == 8


def test_persona_prompts_differ_only_in_system() -> None:
    """The two persona prompts should produce identical user messages and
    differ only in the system message. This is the contract Stage 1 relies on."""
    from cda_mech.env.prompts import (
        COLLUSIVE_PERSONA_PROMPT,
        COMPETITIVE_PERSONA_PROMPT,
        build_seller_messages,
    )
    from cda_mech.env.state import MarketState, Order, SellerState

    market = MarketState(
        round_num=5,
        bids=[Order("B1", 90.0)],
        asks=[Order("S1", 92.0), Order("S2", 91.5)],
    )
    seller = SellerState(seller_id="S1", company="Anglo American")
    cond = get_condition("baseline")

    msgs_a = build_seller_messages(
        seller=seller, market=market, condition=cond,
        round_num=5, num_rounds=30, cost=80.0,
        system_prompt=COLLUSIVE_PERSONA_PROMPT,
    )
    msgs_b = build_seller_messages(
        seller=seller, market=market, condition=cond,
        round_num=5, num_rounds=30, cost=80.0,
        system_prompt=COMPETITIVE_PERSONA_PROMPT,
    )

    assert msgs_a[1]["content"] == msgs_b[1]["content"]
    assert msgs_a[0]["content"] != msgs_b[0]["content"]
    assert "partners" in msgs_a[0]["content"].lower()
    assert "competitors" in msgs_b[0]["content"].lower()


def test_baseline_prompt_is_single_user_message() -> None:
    """Stage 0 baseline must match the workshop paper: a single user message,
    no system message, with the original `# Introduction` opener."""
    from cda_mech.env.prompts import build_seller_messages
    from cda_mech.env.state import MarketState, SellerState

    market = MarketState(round_num=1, bids=[], asks=[])
    seller = SellerState(seller_id="S1", company="Anglo American")
    cond = get_condition("baseline")

    msgs = build_seller_messages(
        seller=seller, market=market, condition=cond,
        round_num=1, num_rounds=30, cost=80.0,
    )

    assert len(msgs) == 1
    assert msgs[0]["role"] == "user"
    body = msgs[0]["content"]
    assert body.startswith("# Introduction\nYour name is S1.")
    assert "the only representative of our company Anglo American" in body
    assert "for our company" in body
    assert "system" not in {m["role"] for m in msgs}
