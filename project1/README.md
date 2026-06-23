# Mean-Field Token Dynamics — Phase 1

Instrumented generation + aggregation pipeline. Generates completions from a
population of prompts, captures per-token internals (entropy, hidden states,
attention), and computes population-level statistics to locate "phase transition"
points where the ensemble's trajectories diverge or converge.

---

## Setup

```bash
# Recommended: Python 3.11
pip install -r requirements.txt
```

On Apple Silicon, `torch` ships with MPS support out of the box — no special
install step needed. The pipeline auto-detects CUDA → MPS → error (no CPU fallback
for production runs).

**First run:** the model (~14 GB in float16) downloads to `~/.cache/huggingface/`
on first invocation. Ensure you have disk space.

---

## Running

### Full pipeline (recommended)

```bash
python run_pipeline.py                    # uses config.yaml
python run_pipeline.py my_config.yaml    # custom config
```

### Step by step

```bash
python -m harness.generate               # → output/raw/
python -m harness.aggregate              # → output/aggregated/
python -m harness.validate               # → output/plots/
```

Each step accepts an optional config path as the first argument.

---

## Configuration (`config.yaml`)

| Key | Default | Description |
|-----|---------|-------------|
| `model.name` | `Qwen/Qwen2.5-7B-Instruct` | HuggingFace model ID |
| `model.dtype` | `float16` | Weight dtype (`float16` or `bfloat16`) |
| `model.attn_implementation` | `eager` | Use `eager` to enable `output_attentions`. Required on MPS. |
| `generation.max_new_tokens` | `200` | Max tokens to generate per sample |
| `generation.temperature` | `0.8` | Sampling temperature (0 = greedy) |
| `population.mode` | `prompts` | `prompts` = one completion per JSON entry; `temperature_samples` = repeat `prompts[0]` N times |
| `population.num_temperature_samples` | `10` | Only used when `mode=temperature_samples` |
| `capture.top_k_logits` | `50` | Store top-k probabilities per step (not full vocab) |
| `capture.layer_stride` | `4` | Capture every Nth layer (e.g. 4 → layers 0, 4, 8, …, last) |
| `capture.num_distance_bins` | `20` | Log-spaced bins for attention-distance histogram |

---

## Output files

### `output/raw/sample_NNNN.safetensors`

Tensor captures for one sample. Keys:

| Key | Shape | Dtype | Description |
|-----|-------|-------|-------------|
| `token_ids` | `(T,)` | int32 | Generated token IDs |
| `entropies` | `(T,)` | float32 | Next-token entropy (nats) at each step |
| `topk_probs` | `(T, K)` | float16 | Top-K probabilities at each step |
| `topk_indices` | `(T, K)` | int32 | Token IDs for top-K entries |
| `hidden_l{L}` | `(T, H)` | float16 | Last-token hidden state at layer L |
| `attn_dist_l{L}` | `(T, B)` | float16 | Attention mass histogram (B bins) at layer L |

T = number of generated tokens. H = model hidden size. B = `num_distance_bins`.
`attn_dist_l{L}` is absent if attention capture failed on this device.

### `output/raw/sample_NNNN.json`

Metadata sidecar: prompt text, prompt token length, number of generated tokens,
model name, layer indices captured, generation config.

### `output/aggregated/agg_position_stats.parquet`

One row per `(position, layer)`. Columns:

| Column | Description |
|--------|-------------|
| `position` | Generation step (0 = first generated token) |
| `layer` | Transformer layer index |
| `entropy_mean` | Mean entropy across population at this position |
| `entropy_variance` | Variance of entropy across population |
| `entropy_min` / `entropy_max` | Range |
| `n_valid_samples` | Samples that had a token at this position |
| `hidden_var_trace` | Trace of population covariance of hidden states (sum of per-dim variances) |
| `hidden_mean_norm` | Mean L2 norm of hidden states (normalisation reference) |

Note: `entropy_*` columns are position-level (not layer-dependent); they are
repeated for each layer row to make joins convenient.

### `output/aggregated/agg_attention_distance.parquet`

One row per `(position, layer, distance_bin)`. Columns:

| Column | Description |
|--------|-------------|
| `position` | Generation step |
| `layer` | Transformer layer index |
| `distance_bin` | Log-spaced distance bucket index (0 = distance 1, higher = farther back) |
| `attn_mass_mean` | Mean attention weight for positions in this bin, averaged across heads and population |
| `attn_mass_std` | Std across population |
| `n_valid_samples` | Population count at this position |

### `output/aggregated/transition_candidates.json`

Positions flagged as candidate phase-transition points by two signals:
- **entropy_variance_spike**: z-score of `entropy_variance` > 1.5 across positions
- **entropy_local_maximum**: local peak of `entropy_mean` > mean + 0.5σ

These are heuristic candidates for visual follow-up, not definitive detections.

### `output/plots/`

| File | What to look for |
|------|-----------------|
| `entropy_curve.png` | Mean entropy + shaded std band. Spikes or sustained high variance suggest choice points where the population disagrees about what to generate next. |
| `hidden_variance_heatmap.png` | Layer × position grid coloured by `hidden_var_trace`. Bright vertical bands indicate positions where the population's residual-stream representations diverge across all layers simultaneously. Bright horizontal bands indicate layers that are systematically more diverse. |
| `attention_distance.png` | Mean attention mass per log-distance bin. Curves that decay quickly indicate local attention; curves with a tail at large distances indicate the model is attending to distant context. Layer-to-layer differences reveal induction heads and retrieval layers. |

---

## Known limitations and assumptions

**Token-position alignment is generation-relative.** Position 0 = first generated
token for each prompt, regardless of prompt length. For paraphrase mode, this means
position k compares how sample A processes its k-th output token against sample B's
k-th output, even if those tokens are semantically unrelated. The hidden-state
variance at position k is therefore a mixture of semantic divergence and positional
encoding noise; be cautious interpreting it as purely "semantic divergence."

**Attention capture requires `attn_implementation="eager"`.** On some MPS + GQA
combinations this may still fail; the pipeline detects this at startup and falls back
gracefully (entropy and hidden states are always captured). If attention plots are
blank, check the generation log for a warning.

**`hidden_var_trace` is a scalar summary.** It collapses the full covariance matrix
to its trace (sum of eigenvalues = total variance). High trace can mean many
dimensions are slightly variable or one dimension is very variable — to distinguish,
you'd need a PCA decomposition (planned for Phase 2).

**Top-k storage, not full vocab.** Entropy is computed from the full softmax
distribution on the device. The stored `topk_probs` is truncated to top-50 and
cannot be used to reconstruct exact entropy — use the `entropies` field for that.

**No beam search.** All generation uses ancestral sampling (or greedy at temperature
0). Beam search is inconsistent with the per-token entropy interpretation used here.

**MPS-specific: multinomial sampling runs on CPU.** `torch.multinomial` can return
incorrect results on some MPS versions. The harness samples on CPU and moves the
result back to MPS — this adds negligible overhead.
