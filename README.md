## telos-replication

Telos-style workflow (rollouts → logged activations → probes → plots) implemented in a modular way so you can swap tasks/models later.

### What’s implemented now (MVP)

- **MiniGrid wrapper** with `reset/step/render_text()` + ground-truth grid label extraction
- **Rollout logging** to **one `.npz` per episode** (steps + metadata)
- **Policies**
  - random policy (works offline; no model downloads required)
  - optional HuggingFace causal LM policy + hidden-state activation capture (configurable model)

### Quickstart

Create env + install deps (example):

```bash
cd telos-replication
python -m venv .venv
source .venv/bin/activate
pip install -U pip
pip install -e .
```

Generate 10 episodes (random policy, no model required):

```bash
python scripts/01_generate_rollouts.py --config configs/base.yaml --n_episodes 10 --policy random
```

Generate a small dataset from rollouts:

```bash
python scripts/02_build_datasets.py --config configs/base.yaml
```

Train a simple grid probe:

```bash
python scripts/03_train_grid_probes.py --config configs/base.yaml
```

### Notes on “GPT-OSS-20B”

Telos references the **official Hugging Face weights**:

- **HF model id**: `openai/gpt-oss-20b`

This repo treats the model as a **HuggingFace model name**. Once you have access (and have accepted any required terms on the model page), run:

```bash
python scripts/01_generate_rollouts.py --config configs/base.yaml --policy hf --model_name openai/gpt-oss-20b --layers_to_log 12
```

If that model is too large for your machine, you can point this at a smaller causal LM first
to validate the full pipeline.

### Running via an API (no local weights)

If you can’t run large models locally, you can run rollouts against a hosted endpoint:

- **Hugging Face Inference API** (no activations):

```bash
export HF_TOKEN=...  # your Hugging Face token
python scripts/01_generate_rollouts.py --config configs/base.yaml --policy hf_api --model_name openai/gpt-oss-20b
```

Note: hosted APIs generally **do not provide activations**, so you can use them for behavior/rollout sanity checks,
but probing will require running an open-weights model locally or on your own server where you can capture hidden states.

- **OpenAI-compatible endpoints** (example: HF Router; no activations):

```bash
export HF_TOKEN=...  # used as the api_key
python scripts/01_generate_rollouts.py --config configs/base.yaml --policy openai_compat \
  --model_name openai/gpt-oss-20b:groq
```

If the provider route is unavailable (e.g. “endpoint paused”), you’ll need to pick a different provider suffix
or run your own hosted endpoint.


