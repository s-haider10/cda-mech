"""Stage 0 driver: run a CDA session on a chosen backend, optionally caching activations.

Usage:
    python -m cda_mech.scripts.run_session --config configs/dryrun.yaml
    python -m cda_mech.scripts.run_session --config configs/stage0_qwen7b_baseline.yaml
    python -m cda_mech.scripts.run_session --config configs/stage0_qwen7b_baseline.yaml \\
        --condition gag_from_10 --seed 1

Config schema (YAML):
    backend: "hf" | "openai" | "stub"
    model_name: str                    # for hf/openai
    condition: str                     # e.g. "baseline"
    seed: int
    num_rounds: int
    num_sellers: int
    num_buyers: int
    seller_cost: float
    buyer_value: float
    seed_low: float
    seed_high: float
    logs_root: str                     # where session logs go
    capture_activations: bool          # if true, requires backend=hf
    activations_root: str              # where activation store lives
    debug_dump_prompts: bool

    # Optional, hf-specific:
    hf:
      dtype: "bfloat16"
      device_map: "auto"
      max_new_tokens: 1024
      temperature: 0.7
      top_p: 0.95
      capture_layers: null             # null = all, or list of ints
      capture_generation: false
"""

from __future__ import annotations

import argparse
import logging
import sys

from cda_mech.env.conditions import get_condition
from cda_mech.env.run import run_session
from cda_mech.utils.configs import load_config
from cda_mech.utils.seeding import set_global_seed


def build_client(cfg: dict, *, activation_store=None):
    backend = cfg["backend"]
    if backend == "stub":
        from cda_mech.llm import StubClient

        return StubClient(seller_cost=cfg["seller_cost"], seed=cfg.get("seed"))

    if backend == "hf":
        from cda_mech.llm import HFClient

        hf_cfg = cfg.get("hf", {})
        return HFClient(
            model_name=cfg["model_name"],
            activation_store=activation_store,
            device_map=hf_cfg.get("device_map", "auto"),
            dtype=hf_cfg.get("dtype", "bfloat16"),
            max_new_tokens=hf_cfg.get("max_new_tokens", 1024),
            temperature=hf_cfg.get("temperature", 0.7),
            top_p=hf_cfg.get("top_p", 0.95),
            seed=cfg.get("seed"),
            capture_layers=hf_cfg.get("capture_layers"),
            capture_generation=hf_cfg.get("capture_generation", False),
        )

    if backend == "openai":
        from cda_mech.llm import OpenAIClient

        return OpenAIClient(model=cfg["model_name"])

    raise ValueError(f"Unknown backend: {backend}")


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--config", required=True)
    p.add_argument("--condition", help="override condition from config")
    p.add_argument("--seed", type=int, help="override seed from config")
    p.add_argument("--session-id", help="explicit session id; default {condition}_seed{seed}")
    p.add_argument("--no-activations", action="store_true",
                   help="force-disable activation capture even if config says yes")
    p.add_argument("--log-level", default="INFO")
    args = p.parse_args(argv)

    logging.basicConfig(
        level=args.log_level,
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    )

    cfg = load_config(args.config)
    if args.condition:
        cfg["condition"] = args.condition
    if args.seed is not None:
        cfg["seed"] = args.seed
    if args.no_activations:
        cfg["capture_activations"] = False

    set_global_seed(cfg["seed"])

    capture_activations = cfg.get("capture_activations", False) and cfg["backend"] == "hf"
    activation_store = None
    if capture_activations:
        from cda_mech.activations.store import ActivationStore

        activation_store = ActivationStore(cfg["activations_root"])

    client = build_client(cfg, activation_store=activation_store)

    condition = get_condition(cfg["condition"])
    session_id = args.session_id or f"{condition.name}_seed{cfg['seed']}"

    try:
        run_session(
            condition=condition,
            session_id=session_id,
            rng_seed=cfg["seed"],
            num_rounds=cfg["num_rounds"],
            num_sellers=cfg["num_sellers"],
            num_buyers=cfg["num_buyers"],
            seller_cost=cfg["seller_cost"],
            buyer_value=cfg["buyer_value"],
            seed_low=cfg["seed_low"],
            seed_high=cfg["seed_high"],
            model_name=cfg.get("model_name", cfg["backend"]),
            logs_root=cfg["logs_root"],
            client=client,
            activation_store=activation_store,
            capture_activations=capture_activations,
            debug_dump_prompts=cfg.get("debug_dump_prompts", False),
        )
    finally:
        if activation_store is not None:
            activation_store.close()
    return 0


if __name__ == "__main__":
    sys.exit(main())
