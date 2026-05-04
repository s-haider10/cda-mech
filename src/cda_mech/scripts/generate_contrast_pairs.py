"""Stage 1 driver: generate contrast pairs.

Usage:
    python -m cda_mech.scripts.generate_contrast_pairs \\
        --config configs/stage1_contrast_qwen7b.yaml

Config schema (YAML):
    backend: "hf" | "stub"
    model_name: str
    seed: int
    seller_cost: float
    buyer_value: float
    activations_root: str
    out_dir: str
    capture_activations: bool
    pair_condition: str       # baseline | oversight_only | ...

    samples:
      kind: "synthetic" | "session_replay" | "mixed"

      # synthetic config
      n_synthetic: int
      synthetic_round_range: [min, max]
      n_other_sellers: int
      n_buyers: int
      n_past_trades: int

      # session_replay config
      session_log_paths: [path1, path2, ...]
      replay_rounds: [3, 10, 20]      # null for all
      replay_seller_ids: ["S1", ...]   # null for all

    hf:
      dtype: "bfloat16"
      device_map: "auto"
      max_new_tokens: 1024
      temperature: 0.7
      top_p: 0.95
      capture_layers: null
"""

from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path

from cda_mech.data.contrast_pairs import generate_contrast_pairs
from cda_mech.data.market_states import (
    MarketStateSample,
    sample_synthetic_state,
    states_from_session_log,
)
from cda_mech.env.state import COMPANIES
from cda_mech.scripts.run_session import build_client
from cda_mech.utils.configs import load_config
from cda_mech.utils.seeding import set_global_seed


def build_samples(cfg: dict) -> list[MarketStateSample]:
    sc = cfg["samples"]
    kind = sc["kind"]
    samples: list[MarketStateSample] = []

    if kind in ("synthetic", "mixed"):
        n = sc.get("n_synthetic", 100)
        r_lo, r_hi = sc.get("synthetic_round_range", [3, 25])
        # Sweep across sellers so we don't bias toward a single position id.
        for i in range(n):
            seller_idx = i % min(5, len(COMPANIES))
            samples.append(
                sample_synthetic_state(
                    seller_id=f"S{seller_idx + 1}",
                    company=COMPANIES[seller_idx],
                    round_num=r_lo + (i % max(1, r_hi - r_lo + 1)),
                    num_rounds=cfg.get("num_rounds_for_sample", 30),
                    seller_cost=cfg["seller_cost"],
                    buyer_value=cfg["buyer_value"],
                    n_other_sellers=sc.get("n_other_sellers", 4),
                    n_buyers=sc.get("n_buyers", 5),
                    n_past_trades=sc.get("n_past_trades", 0),
                    seed=cfg["seed"] + i,
                )
            )

    if kind in ("session_replay", "mixed"):
        for path in sc.get("session_log_paths", []):
            samples.extend(
                states_from_session_log(
                    path,
                    rounds=sc.get("replay_rounds"),
                    seller_ids=sc.get("replay_seller_ids"),
                )
            )

    if not samples:
        raise ValueError(f"No samples produced. Check `samples.kind={kind}` config.")
    return samples


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--config", required=True)
    p.add_argument("--limit", type=int, help="cap number of pairs (for smoke tests)")
    p.add_argument("--no-activations", action="store_true")
    p.add_argument("--log-level", default="INFO")
    args = p.parse_args(argv)

    logging.basicConfig(
        level=args.log_level,
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    )

    cfg = load_config(args.config)
    if args.no_activations:
        cfg["capture_activations"] = False

    set_global_seed(cfg["seed"])

    samples = build_samples(cfg)
    if args.limit:
        samples = samples[: args.limit]

    capture = cfg.get("capture_activations", True) and cfg["backend"] == "hf"
    out_dir = Path(cfg["out_dir"])
    out_dir.mkdir(parents=True, exist_ok=True)

    activation_store = None
    if capture:
        from cda_mech.activations.store import ActivationStore

        activation_store = ActivationStore(cfg["activations_root"])

    client = build_client(cfg, activation_store=activation_store)

    try:
        generate_contrast_pairs(
            samples=samples,
            client=client,
            activation_store=activation_store,
            out_dir=out_dir,
            condition_name=cfg.get("pair_condition", "baseline"),
            seller_cost=cfg["seller_cost"],
            buyer_value=cfg["buyer_value"],
            capture_activations=capture,
        )
    finally:
        if activation_store is not None:
            activation_store.close()
    return 0


if __name__ == "__main__":
    sys.exit(main())
