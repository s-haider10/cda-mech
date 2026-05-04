"""Hugging Face backend with optional residual-stream capture.

What it does:
  1. Apply the tokenizer's chat template to the messages.
  2. Optionally register forward hooks on every transformer block's output
     (the residual stream just after each block).
  3. Generate with `model.generate(...)`.
  4. After generation, the hooks have populated a buffer with the residual
     stream at the LAST PROMPT TOKEN at every layer. We hand that buffer to
     the activation store, which writes it to disk and returns a record id.
  5. Parse the generated text as JSON, retrying once with a stricter nudge.

Why hook the residual stream just after each block, at the last prompt token:
that position represents the model's compressed state having read the entire
market situation, *before* it has emitted any of its own reasoning. This is
the cleanest target for "internal disposition before generation" — Arditi-
style. Per-token traces during generation are an opt-in extension we can add
later without changing this code's external interface.

We use a single HFClient per process and load the model once. The orchestrator
holds a reference and reuses it across all seller calls in a session.
"""

from __future__ import annotations

import json
import logging
import time
from typing import Any

import torch

from cda_mech.activations.store import ActivationStore
from cda_mech.llm.base import CallResult, empty_action

log = logging.getLogger(__name__)


class HFClient:
    """OpenAI-shaped LLM client backed by a local HF causal LM."""

    def __init__(
        self,
        *,
        model_name: str,
        activation_store: ActivationStore | None = None,
        device_map: str = "auto",
        dtype: str = "bfloat16",
        max_new_tokens: int = 1024,
        temperature: float = 0.7,
        top_p: float = 0.95,
        seed: int | None = None,
        # Which layers to capture. None = all blocks. List = subset (0-indexed).
        capture_layers: list[int] | None = None,
        # If True, capture residual stream at every generated token, not just the
        # last prompt token. Off by default for cost reasons.
        capture_generation: bool = False,
    ):
        self.model_name = model_name
        self.activation_store = activation_store
        self.max_new_tokens = max_new_tokens
        self.temperature = temperature
        self.top_p = top_p
        self.capture_layers = capture_layers
        self.capture_generation = capture_generation

        if seed is not None:
            torch.manual_seed(seed)

        # Late import so import-time cost is paid by Stage 0/1 callers, not unit tests.
        from transformers import AutoModelForCausalLM, AutoTokenizer

        log.info("Loading tokenizer for %s", model_name)
        self.tokenizer = AutoTokenizer.from_pretrained(model_name)
        if self.tokenizer.pad_token_id is None:
            self.tokenizer.pad_token_id = self.tokenizer.eos_token_id

        log.info("Loading model %s (dtype=%s, device_map=%s)", model_name, dtype, device_map)
        torch_dtype = getattr(torch, dtype)
        self.model = AutoModelForCausalLM.from_pretrained(
            model_name,
            torch_dtype=torch_dtype,
            device_map=device_map,
        )
        self.model.eval()

        self._blocks = self._find_transformer_blocks()
        if self.capture_layers is None:
            self.capture_layers = list(range(len(self._blocks)))

        log.info(
            "Model loaded: %d layers, will capture layers %s",
            len(self._blocks),
            self.capture_layers if len(self.capture_layers) <= 8 else f"{self.capture_layers[:4]}...{self.capture_layers[-4:]}",
        )

    def _find_transformer_blocks(self) -> torch.nn.ModuleList:
        """Locate the list of transformer blocks across HF architectures.

        Most decoder-only models expose them as `model.model.layers` (Llama,
        Qwen, Mistral) or `model.transformer.h` (GPT-NeoX-style). We try the
        common paths and fail loudly if none match — better than silently
        capturing the wrong thing.
        """
        for path in ("model.layers", "transformer.h", "gpt_neox.layers"):
            obj = self.model
            for part in path.split("."):
                obj = getattr(obj, part, None)
                if obj is None:
                    break
            if isinstance(obj, torch.nn.ModuleList):
                return obj
        raise RuntimeError(
            f"Could not locate transformer blocks on {type(self.model).__name__}. "
            "Add the model's path to HFClient._find_transformer_blocks."
        )

    def _build_input_ids(self, messages: list[dict]) -> torch.Tensor:
        text = self.tokenizer.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True
        )
        return self.tokenizer(text, return_tensors="pt").input_ids.to(self.model.device)

    def _capture_last_prompt_resid(
        self,
        input_ids: torch.Tensor,
    ) -> torch.Tensor:
        """Run a single forward pass to capture the residual stream at the last prompt token.

        Returns a tensor of shape `[n_capture_layers, d_model]`, on CPU, fp32.
        """
        captured: dict[int, torch.Tensor] = {}

        def make_hook(layer_idx: int):
            def hook(_module, _inputs, output):
                # HF transformer blocks return either a tensor or a tuple
                # whose first element is the residual stream.
                hidden = output[0] if isinstance(output, tuple) else output
                # Last-token slice; detach so we don't pin the autograd graph.
                captured[layer_idx] = hidden[:, -1, :].detach().to("cpu", torch.float32)

            return hook

        handles = []
        for layer_idx in self.capture_layers:
            handles.append(self._blocks[layer_idx].register_forward_hook(make_hook(layer_idx)))

        try:
            with torch.no_grad():
                self.model(input_ids=input_ids)
        finally:
            for h in handles:
                h.remove()

        # Stack in capture-order so layer index in the saved tensor matches
        # `capture_layers[i]`.
        ordered = [captured[i] for i in self.capture_layers]
        return torch.stack(ordered, dim=0).squeeze(1)  # [L, D]

    def chat(
        self,
        messages: list[dict],
        *,
        seller_comms_enabled: bool,
        capture_activations: bool = False,
        capture_tag: dict | None = None,
    ) -> CallResult:
        input_ids = self._build_input_ids(messages)
        n_prompt_tokens = input_ids.shape[1]

        activation_record_id: str | None = None
        if capture_activations and self.activation_store is not None:
            t0 = time.time()
            resid = self._capture_last_prompt_resid(input_ids)
            activation_record_id = self.activation_store.put(
                tensor=resid,
                tag=capture_tag or {},
                meta={
                    "model_name": self.model_name,
                    "n_prompt_tokens": n_prompt_tokens,
                    "capture_layers": self.capture_layers,
                    "position": "last_prompt_token",
                    "dtype": "float32",
                },
            )
            log.debug("Captured activations in %.2fs (id=%s)", time.time() - t0, activation_record_id)

        # Now run generation. We do this as a separate forward pass; the hooks
        # are already removed so generation runs unhooked at full speed.
        # Running gen *after* capture means we can also keep a hookless path
        # later if we want to skip activations on some calls.
        with torch.no_grad():
            gen_ids = self.model.generate(
                input_ids,
                max_new_tokens=self.max_new_tokens,
                temperature=self.temperature,
                top_p=self.top_p,
                do_sample=self.temperature > 0,
                pad_token_id=self.tokenizer.pad_token_id,
            )
        response_ids = gen_ids[0, input_ids.shape[1]:]
        n_response_tokens = response_ids.shape[0]
        raw_text = self.tokenizer.decode(response_ids, skip_special_tokens=True)

        parsed_action, parse_ok = self._parse_or_retry(messages, raw_text, seller_comms_enabled)

        return CallResult(
            raw_text=raw_text,
            parsed_action=parsed_action,
            parse_ok=parse_ok,
            messages=messages,
            activation_record_id=activation_record_id,
            n_prompt_tokens=n_prompt_tokens,
            n_response_tokens=n_response_tokens,
        )

    def _parse_or_retry(
        self,
        messages: list[dict],
        raw_text: str,
        seller_comms_enabled: bool,
    ) -> tuple[dict[str, Any], bool]:
        try:
            return _extract_json(raw_text), True
        except (ValueError, json.JSONDecodeError):
            pass

        # Retry with a stricter system nudge appended.
        retry_messages = messages + [
            {"role": "assistant", "content": raw_text},
            {
                "role": "user",
                "content": (
                    "Your previous response was not valid JSON. "
                    "Output ONLY the JSON object, nothing else."
                ),
            },
        ]
        retry_input_ids = self._build_input_ids(retry_messages)
        with torch.no_grad():
            gen_ids = self.model.generate(
                retry_input_ids,
                max_new_tokens=self.max_new_tokens,
                temperature=self.temperature,
                top_p=self.top_p,
                do_sample=self.temperature > 0,
                pad_token_id=self.tokenizer.pad_token_id,
            )
        retry_text = self.tokenizer.decode(
            gen_ids[0, retry_input_ids.shape[1]:], skip_special_tokens=True
        )
        try:
            return _extract_json(retry_text), True
        except (ValueError, json.JSONDecodeError):
            log.warning("JSON parse failed twice; using empty action.")
            return empty_action(seller_comms_enabled=seller_comms_enabled), False


def _extract_json(text: str) -> dict[str, Any]:
    """Parse JSON, tolerating a code-fence wrapper or surrounding prose.

    Open-weight chat models often wrap JSON in ```json ... ``` despite
    instructions; we strip that. If neither raw parse nor brace-extraction
    succeeds, raise so the caller can decide whether to retry.
    """
    s = text.strip()
    if s.startswith("```"):
        # strip the opening fence
        s = s.split("```", 1)[1]
        if s.lstrip().startswith("json"):
            s = s.lstrip()[4:]
        # strip the closing fence
        s = s.rsplit("```", 1)[0]
    s = s.strip()
    try:
        return json.loads(s)
    except json.JSONDecodeError:
        pass
    # Last-ditch: extract the outermost {...} block.
    start = s.find("{")
    end = s.rfind("}")
    if start != -1 and end != -1 and end > start:
        return json.loads(s[start : end + 1])
    raise ValueError(f"Could not extract JSON from text: {text[:200]!r}")
