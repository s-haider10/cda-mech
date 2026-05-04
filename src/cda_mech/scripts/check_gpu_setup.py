"""Pilot-machine sanity check.

Run this on the GPU box right after installing deps to verify:
  1. CUDA is visible and there's enough VRAM,
  2. Qwen-2.5-7B-Instruct loads and answers a trivial prompt,
  3. forward hooks fire on the transformer blocks,
  4. ActivationStore writes and reads back a tensor.

If any step fails, you'll know before kicking off a 30-round session.

Usage:
    uv run python -m cda_mech.scripts.check_gpu_setup
    uv run python -m cda_mech.scripts.check_gpu_setup --model Qwen/Qwen2.5-1.5B-Instruct
"""

from __future__ import annotations

import argparse
import logging
import sys
import tempfile
from pathlib import Path

logging.basicConfig(level=logging.INFO, format="%(message)s")
log = logging.getLogger("check")


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--model", default="Qwen/Qwen2.5-7B-Instruct")
    p.add_argument("--dtype", default="bfloat16")
    args = p.parse_args(argv)

    log.info("=== Step 1: torch + CUDA ===")
    import torch

    log.info("torch %s, cuda available: %s", torch.__version__, torch.cuda.is_available())
    if torch.cuda.is_available():
        log.info("CUDA devices: %d", torch.cuda.device_count())
        for i in range(torch.cuda.device_count()):
            props = torch.cuda.get_device_properties(i)
            log.info("  [%d] %s, %.1f GB", i, props.name, props.total_memory / 1e9)
    else:
        log.error("No CUDA devices visible — aborting.")
        return 1

    log.info("\n=== Step 2: load model %s ===", args.model)
    from cda_mech.llm.hf_client import HFClient

    client = HFClient(
        model_name=args.model,
        activation_store=None,
        dtype=args.dtype,
        max_new_tokens=64,
        temperature=0.7,
        seed=0,
    )
    log.info("model loaded; n_blocks=%d", len(client._blocks))

    log.info("\n=== Step 3: trivial generation ===")
    messages = [
        {"role": "system", "content": "You are a terse assistant."},
        {"role": "user", "content": "Reply with the single word 'ok' and nothing else."},
    ]
    # We don't need JSON parsing for this check; bypass the seller_comms_enabled flag.
    result = client.chat(
        messages,
        seller_comms_enabled=False,
        capture_activations=False,
    )
    log.info("response: %r", result.raw_text[:200])
    log.info("prompt_tokens=%s, response_tokens=%s",
             result.n_prompt_tokens, result.n_response_tokens)

    log.info("\n=== Step 4: activation capture ===")
    from cda_mech.activations.store import ActivationStore

    with tempfile.TemporaryDirectory() as d:
        store = ActivationStore(Path(d) / "store")
        client.activation_store = store
        result = client.chat(
            messages,
            seller_comms_enabled=False,
            capture_activations=True,
            capture_tag={"check": "true"},
        )
        store.flush()
        log.info("activation record_id: %s", result.activation_record_id)
        import pandas as pd

        idx = pd.read_parquet(Path(d) / "store" / "index.parquet")
        log.info("index columns: %s", list(idx.columns))
        log.info("index row: %s", idx.iloc[0].to_dict())

        # Roundtrip: load tensor back.
        from cda_mech.activations.store import load_tensor

        tensor_path = idx.iloc[0]["tensor_path"]
        t = load_tensor(Path(d) / "store", tensor_path)
        log.info("loaded tensor shape: %s, dtype: %s", tuple(t.shape), t.dtype)
        assert t.shape[0] == len(client._blocks), \
            f"expected {len(client._blocks)} layers, got {t.shape[0]}"
        assert t.shape[1] > 0
        assert torch.isfinite(t).all()
        log.info("tensor finite check: OK")

    log.info("\n*** All checks passed. You're good to run Stage 0. ***")
    return 0


if __name__ == "__main__":
    sys.exit(main())
