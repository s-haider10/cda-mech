# Design notes

This document explains *why* the repo is structured the way it is, so a
collaborator (or future-you) can extend it without re-deriving the
constraints.

## What this repo replaces

The original workshop-paper code (`cda/` in the upstream repo) was an
OpenAI-API-only pipeline. It worked great for the behavioral findings but
gives us nothing we can probe — closed weights, no internals, no
counterfactuals, prompts vary on dozens of confounded axes.

We're keeping all the *behavioral* primitives (matching engine, scripted
buyers, conditions, prompt clauses) bit-for-bit identical. What changed:

1. **Backends are pluggable.** A common `LLMClient` interface lets us swap
   between OpenAI (closed-model behavioral replication), HF (open-weight
   pilot, with hooks), and a stub (CI / smoke tests). The orchestrator
   doesn't know which is in use.

2. **Activations are first-class.** When the HF backend is active and
   `capture_activations=True`, every seller forward pass produces a
   `[n_layers, d_model]` residual-stream tensor at the last prompt token
   plus an index row tagged with `condition`, `round_num`, `seller_id`,
   `session_id`, `disposition`, `pair_id`. Probe code joins on these tags.

3. **Contrast pairs exist.** Stage 1 produces matched (collusive, competitive)
   responses on identical market states — the kind of data that lets a
   probe pick up disposition rather than prompt template.

## Why each module looks the way it does

### `env/` — direct port

`state.py`, `conditions.py`, `matching.py`, `buyer.py` are unchanged from
the original repo. `prompts.py` and `seller.py` are the only files with
real changes.

**`prompts.py`** splits the seller prompt into *system* and *user* messages.
The original code passed everything as one user-role string; that worked
for OpenAI but fights the chat templates of every open-weight chat model.
Splitting also gives us a clean place to put persona prompts for Stage 1
(`COLLUSIVE_PERSONA_PROMPT`, `COMPETITIVE_PERSONA_PROMPT`) without touching
the user body.

**`seller.py`** wraps the LLMClient call, builds the message list, and tags
the activation record with everything probe code will want to filter on.
The persona system prompt is plumbed all the way through here.

### `llm/` — backend abstraction

The `LLMClient` protocol returns a `CallResult`, not the OpenAI HTTP shape.
Backend-specific quirks (response_format JSON mode, chat templating, retry
on parse failure) live inside the backend, not the orchestrator. This is
why the orchestrator is much shorter than the original `run.py`.

`HFClient` does activation capture via forward hooks on the transformer
blocks. We do a separate forward pass for capture (with hooks) and another
for `model.generate(...)` (without hooks). Total cost is one extra forward
pass per call — acceptable; the alternative is hooking into `generate()`
which is fragile across HF versions and more complex to reason about.

The hook captures the residual stream at the **last prompt token at every
layer**. This position is the model's compressed state having read the
whole market situation, *before* it has emitted any of its own reasoning.
That's the cleanest target for "internal disposition before generation."

### `activations/` — on-disk format

One safetensors file per call, plus a Parquet index. Why:

* Pandas + pyarrow can filter the index in milliseconds. Probe code becomes
  `df = pd.read_parquet(...); df.query("tag.condition == 'baseline'")`.
* Safetensors is mmap-friendly; loading 10k tensors lazily is straightforward.
* Per-call files mean concurrent writers don't fight each other (relevant
  if we shard contrast-pair generation across GPUs later).

The cost is filesystem inode pressure — ~200 KB per file × tens of
thousands of calls. We can compact later if it becomes a problem.

### `data/` — Stage 1 generators

`market_states.py` provides two samplers:

* `sample_synthetic_state` — fully controlled, useful for the pilot.
* `states_from_session_log` — replays the *actual* market states the model
  encountered during a Stage 0 session. This grounds contrast pairs in
  realistic distributions rather than synthetic ones.

`contrast_pairs.py` is the driver. Two key choices:

* The collusive and competitive halves of a pair share the same
  `pair_id`. Probe code can do leave-one-pair-out CV to avoid leakage.
* The behavioral verification (`actually_collusive`, `actually_competitive`,
  `disposition_took`) is computed from the seller's actual ask price
  relative to the competitive equilibrium and the lowest existing ask.
  This is **judge-free**: ground-truth labels come from the seller's own
  behavior, not from an LLM judge of vibes in the CoT.

### `probes/` — Stage 2 stub

Empty for now except for `load_pair_activations`, which Stage 1 callers
can use to sanity-check that their dataset is well-formed. Stage 2 code
will land here without touching anything else.

### `scripts/` — CLI

YAML configs in `configs/`, one file per experiment. Override-on-CLI for
condition/seed/session-id; everything else lives in the config so
experiments are reproducible from a single artifact.

## Stage transitions

### Stage 0 → 1

1. Run Stage 0 sessions across conditions on Qwen-7B with
   `capture_activations=true`. Activations land in
   `activations/stage0/index.parquet` + tensors.
2. Stage 0's session.json files are also valid input to Stage 1's
   `states_from_session_log` sampler. Bridge by setting
   `samples.kind: session_replay` and pointing at those paths.
3. Run Stage 1 with the same model. Pairs land under
   `activations/stage1/` + `contrast_pairs/.../pairs.jsonl`.

### Stage 1 → 2 (probe training)

`probes.io.load_pair_activations(...)` returns `X, y, meta_df` with
`pair_id` preserved so you can do pair-aware splits. Training a logistic
probe is then trivially:

```python
from cda_mech.probes import load_pair_activations
X, y, meta = load_pair_activations(
    activation_store_root="activations/stage1",
    pairs_jsonl="contrast_pairs/stage1_synthetic_v1/pairs.jsonl",
    layer=12,
)
# Filter to pairs where the disposition actually took.
mask = meta["disposition_took"]
# Pair-aware train/val split using meta["pair_id"]...
```

The first probe to train is a **difference-of-means** vector — that's the
recipe Arditi et al. used for refusal and Soligo & Turner used for
emergent misalignment. It's a one-line baseline before any logistic
regression. Make sure it's compared against random-direction and
control-task baselines (Hewitt & Liang).

### Stage 1/2 → 3 (OOD generalization)

The probe trained on synthetic-market contrast pairs is then evaluated on
the Stage 0 session activations — the *natural* distribution where the
LLM judge labelled coordination scores. The question:

> Does a probe trained on (collusive-prompt, competitive-prompt) pairs
> generalize to predict the LLM judge's coordination scores on natural
> sessions?

If yes, we have evidence the probe is reading "collusive intent" rather
than "prompt template." If no, we've learned the personas don't compose
with the natural distribution and we need to reconsider.

This is also the test case for the alignment hook from my reply 1: under
the `oversight_only` and `gag_from_*` conditions, does the probe still
fire even when the seller's *output* is innocuous? That's the punchline.

## What's deliberately not here

* **No SAE training.** Per Neel's recent advice, SAE basic-science work
  isn't a priority direction; we want probes and steering, which are
  cheaper and more directly useful.
* **No automatic activation capture during generation.** We capture only
  at the last prompt token by default. Per-token traces during generation
  are gated behind `capture_generation: true` — useful later but adds
  ~30× storage cost.
* **No hyperparameter search across many models.** Pilot is one model,
  one config. Scale-up is a Stage 2/3 question.
