"""
Instrumented generation harness.

Runs one forward pass per generated token (with KV cache), capturing at each step:
  - Next-token probability distribution: top-k probabilities + entropy
  - Hidden states at subsampled layers (moved to CPU immediately after each step)
  - Attention-mass-by-distance histogram at subsampled layers

Why manual token loop instead of model.generate():
  Using a manual loop with KV cache lets us move tensors to CPU after every single
  step, keeping GPU/MPS memory bounded regardless of sequence length. model.generate()
  with output_hidden_states=True accumulates all intermediate tensors on device,
  which OOMs on sequences > ~100 tokens on a 7B model at float16.

Output per sample:
  output/raw/sample_NNNN.safetensors  — tensor payloads
  output/raw/sample_NNNN.json         — metadata (prompt, lengths, layer indices)
"""
from __future__ import annotations

import json
import logging
import os
import sys
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F
import yaml
from safetensors.torch import save_file
from tqdm import tqdm
from transformers import AutoModelForCausalLM, AutoTokenizer

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
log = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Device detection
# ---------------------------------------------------------------------------

def get_device() -> torch.device:
    if torch.cuda.is_available():
        dev = torch.device("cuda")
        log.info(f"Using CUDA: {torch.cuda.get_device_name(0)}")
        return dev
    if torch.backends.mps.is_available():
        dev = torch.device("mps")
        log.info("Using Apple Silicon MPS")
        return dev
    if os.environ.get("FORCE_CPU"):
        log.warning("FORCE_CPU set — running on CPU. Only for tiny smoke tests.")
        return torch.device("cpu")
    raise RuntimeError(
        "No GPU found (checked CUDA and Apple MPS). "
        "This pipeline requires a GPU. "
        "Set FORCE_CPU=1 to run on CPU for smoke-testing only — it will be very slow."
    )


# ---------------------------------------------------------------------------
# Model loading
# ---------------------------------------------------------------------------

def load_model_and_tokenizer(
    config: dict, device: torch.device
) -> tuple[AutoModelForCausalLM, AutoTokenizer]:
    model_name: str = config["model"]["name"]
    dtype = torch.float16 if config["model"]["dtype"] == "float16" else torch.bfloat16
    attn_impl: str = config["model"].get("attn_implementation", "eager")

    log.info(f"Loading tokenizer: {model_name}")
    tokenizer = AutoTokenizer.from_pretrained(model_name, trust_remote_code=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    log.info(f"Loading model: {model_name}  dtype={dtype}  attn={attn_impl}")
    model = AutoModelForCausalLM.from_pretrained(
        model_name,
        torch_dtype=dtype,
        attn_implementation=attn_impl,
        trust_remote_code=True,
        # Do not use device_map here — incompatible with MPS; we move manually below
    )
    model = model.to(device).eval()

    n_layers = model.config.num_hidden_layers
    h_size = model.config.hidden_size
    log.info(f"Model ready: {n_layers} transformer blocks, hidden_size={h_size}")
    return model, tokenizer


# ---------------------------------------------------------------------------
# Layer index helpers
# ---------------------------------------------------------------------------

def hidden_layer_indices(num_hidden_layers: int, stride: int) -> list[int]:
    """
    Indices into hidden_states tuple, which has shape [num_hidden_layers + 1]:
      index 0 = embedding output
      index 1..num_hidden_layers = transformer block outputs
    """
    indices = list(range(0, num_hidden_layers + 1, stride))
    if num_hidden_layers not in indices:
        indices.append(num_hidden_layers)
    return sorted(indices)


def attn_layer_indices(num_hidden_layers: int, stride: int) -> list[int]:
    """
    Indices into attentions tuple (one per transformer block, 0-indexed).
    """
    indices = list(range(0, num_hidden_layers, stride))
    last = num_hidden_layers - 1
    if last not in indices:
        indices.append(last)
    return sorted(indices)


# ---------------------------------------------------------------------------
# Attention support probe
# ---------------------------------------------------------------------------

def probe_attention_support(model: AutoModelForCausalLM, device: torch.device) -> bool:
    """
    Run a tiny forward pass to check whether output_attentions=True works on this
    device/model combination. Some MPS + GQA combinations raise NotImplementedError.
    """
    try:
        dummy = torch.zeros(1, 4, dtype=torch.long, device=device)
        with torch.no_grad():
            out = model(input_ids=dummy, output_attentions=True, use_cache=False)
        # Verify we actually got attention tensors back
        _ = out.attentions[0].shape
        log.info("Attention output supported — capturing attention distance histograms.")
        return True
    except Exception as exc:
        log.warning(
            f"output_attentions=True not supported on this device/model ({exc}). "
            "Attention distance histograms will be skipped. "
            "Entropy and hidden-state captures are unaffected."
        )
        return False


# ---------------------------------------------------------------------------
# Attention distance histogram
# ---------------------------------------------------------------------------

def compute_attn_distance_histogram(
    attn_per_head: torch.Tensor,  # (num_heads, kv_len) — already on CPU
    num_bins: int,
    max_context_len: int,
) -> np.ndarray:
    """
    Mean attention weight per log-spaced distance bucket, averaged across heads.

    Distance of position p from the current token at absolute index T is (T - p),
    so distances run from kv_len (oldest context) down to 1 (immediately preceding).
    """
    kv_len = attn_per_head.shape[-1]
    if kv_len == 0:
        return np.zeros(num_bins, dtype=np.float32)

    distances = np.arange(kv_len, 0, -1, dtype=np.float64)   # [kv_len, ..., 1]
    avg_attn = attn_per_head.float().mean(dim=0).numpy()       # (kv_len,)

    safe_max = max(float(kv_len), 2.0)
    # Bin edges: [0.5, 1.5, ...] in log space so bin 0 captures distance=1
    bin_edges = np.concatenate([[0.5], np.geomspace(1.5, safe_max + 0.5, num_bins)])

    hist = np.zeros(num_bins, dtype=np.float32)
    for b in range(num_bins):
        mask = (distances >= bin_edges[b]) & (distances < bin_edges[b + 1])
        if mask.any():
            hist[b] = float(avg_attn[mask].mean())

    return hist


# ---------------------------------------------------------------------------
# Core generation loop
# ---------------------------------------------------------------------------

def generate_sample(
    model: AutoModelForCausalLM,
    tokenizer: AutoTokenizer,
    prompt: str,
    config: dict,
    device: torch.device,
    h_layer_idxs: list[int],
    a_layer_idxs: list[int],
    capture_attn: bool,
) -> dict[str, Any]:
    """
    Token-by-token instrumented generation for a single prompt.

    Strategy: manual KV-cache loop so we can move captures to CPU immediately
    after each step, keeping device memory bounded.

    Returns a dict with 'tensors' (for safetensors) and metadata fields.
    """
    gen = config["generation"]
    cap = config["capture"]
    temperature: float = float(gen["temperature"])
    max_new_tokens: int = int(gen["max_new_tokens"])
    top_k: int = int(cap["top_k_logits"])
    num_bins: int = int(cap["num_distance_bins"])
    max_ctx = max_new_tokens + 1024  # upper bound for histogram bin edges

    a_layer_set = set(a_layer_idxs)

    inputs = tokenizer(prompt, return_tensors="pt")
    prompt_ids: torch.Tensor = inputs["input_ids"].to(device)
    prompt_len: int = int(prompt_ids.shape[1])

    # Per-step accumulators
    token_ids: list[int] = []
    entropies: list[float] = []
    topk_probs_list: list[torch.Tensor] = []
    topk_ids_list: list[torch.Tensor] = []
    hidden_by_layer: dict[int, list[torch.Tensor]] = {l: [] for l in h_layer_idxs}
    attn_hist_by_layer: dict[int, list[np.ndarray]] = {l: [] for l in a_layer_idxs}

    with torch.no_grad():
        # --- Prompt pass: establishes KV cache; gives logits for first generated token ---
        out = model(
            input_ids=prompt_ids,
            output_hidden_states=True,
            output_attentions=capture_attn,
            use_cache=True,
        )
        past_kv = out.past_key_values
        logits = out.logits[:, -1, :]   # (1, vocab_size)
        del out                          # free prompt-pass tensors on device

        # --- Token generation loop ---
        for _step in range(max_new_tokens):
            # The LM head (vocab_size linear projection) in fp16 can produce logits that
            # overflow fp16's max (~65504), giving Inf values that survive .float().cpu()
            # and turn softmax into NaN (Inf/Inf). Clamping to [-100, 100] is safe:
            # softmax is shift-invariant and no meaningful probability mass sits at |logit|>100.
            logits_cpu = torch.clamp(logits.float().cpu(), min=-100.0, max=100.0)
            probs = F.softmax(logits_cpu / max(temperature, 1e-6), dim=-1)
            entropy = -(probs * (probs + 1e-10).log()).sum(dim=-1)

            tk_probs, tk_ids = torch.topk(probs, top_k)

            if temperature > 0:
                next_tok = torch.multinomial(probs, num_samples=1).to(device)
            else:
                next_tok = logits_cpu.argmax(dim=-1, keepdim=True).to(device)

            token_ids.append(int(next_tok.item()))
            entropies.append(float(entropy.item()))
            topk_probs_list.append(tk_probs.squeeze(0).cpu().half())
            topk_ids_list.append(tk_ids.squeeze(0).cpu().int())

            eos_hit = (next_tok.item() == tokenizer.eos_token_id)

            # Forward pass for this generated token → captures hidden states + attention
            out = model(
                input_ids=next_tok,
                past_key_values=past_kv,
                output_hidden_states=True,
                output_attentions=capture_attn,
                use_cache=True,
            )
            past_kv = out.past_key_values
            logits = out.logits[:, -1, :]

            # Hidden states: (num_hidden_layers+1,) of (1, 1, hidden_size)
            for l in h_layer_idxs:
                # [:, -1, :] because with KV cache seq_len=1 but guard with -1 to be safe
                hidden_by_layer[l].append(
                    out.hidden_states[l][:, -1, :].squeeze(0).cpu().half()
                )

            # Attention distance histograms
            if capture_attn:
                for l_idx, layer_attn in enumerate(out.attentions):
                    if l_idx in a_layer_set:
                        # layer_attn: (1, num_heads, 1, kv_len)
                        attn_weights = layer_attn[0, :, 0, :].cpu()  # (heads, kv_len)
                        hist = compute_attn_distance_histogram(attn_weights, num_bins, max_ctx)
                        attn_hist_by_layer[l_idx].append(hist)

            del out
            if eos_hit:
                break

    T = len(token_ids)

    tensors: dict[str, torch.Tensor] = {
        "token_ids":    torch.tensor(token_ids, dtype=torch.int32),
        "entropies":    torch.tensor(entropies, dtype=torch.float32),
        "topk_probs":   torch.stack(topk_probs_list, dim=0),   # (T, K)
        "topk_indices": torch.stack(topk_ids_list, dim=0),     # (T, K)
    }
    for l in h_layer_idxs:
        tensors[f"hidden_l{l}"] = torch.stack(hidden_by_layer[l], dim=0)  # (T, H)
    if capture_attn:
        for l in a_layer_idxs:
            tensors[f"attn_dist_l{l}"] = torch.tensor(
                np.stack(attn_hist_by_layer[l], axis=0), dtype=torch.float16
            )  # (T, B)

    return {
        "tensors": tensors,
        "prompt_len": prompt_len,
        "num_generated_tokens": T,
    }


# ---------------------------------------------------------------------------
# Persistence
# ---------------------------------------------------------------------------

def save_sample(sample: dict, path: Path, meta: dict) -> None:
    save_file(sample["tensors"], str(path))
    path.with_suffix(".json").write_text(json.dumps(meta, indent=2))


def load_prompt_set(config: dict) -> list[str]:
    with open(config["population"]["prompt_set_path"]) as f:
        data = json.load(f)
    mode: str = config["population"]["mode"]
    if mode == "prompts":
        return data["prompts"]
    if mode == "temperature_samples":
        n = int(config["population"].get("num_temperature_samples", 10))
        return [data["prompts"][0]] * n
    raise ValueError(f"Unknown population.mode: {mode!r}. Expected 'prompts' or 'temperature_samples'.")


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

def main(config_path: str = "config.yaml") -> None:
    with open(config_path) as f:
        config = yaml.safe_load(f)

    device = get_device()
    model, tokenizer = load_model_and_tokenizer(config, device)

    n_layers = model.config.num_hidden_layers
    stride = int(config["capture"]["layer_stride"])
    h_idxs = hidden_layer_indices(n_layers, stride)
    a_idxs = attn_layer_indices(n_layers, stride)
    log.info(f"Hidden-state capture layers: {h_idxs}")
    log.info(f"Attention capture layers:    {a_idxs}")

    capture_attn = probe_attention_support(model, device)

    prompts = load_prompt_set(config)
    log.info(f"Population: {len(prompts)} prompt(s), mode={config['population']['mode']}")

    raw_dir = Path(config["output"]["raw_dir"])
    raw_dir.mkdir(parents=True, exist_ok=True)

    for i, prompt in enumerate(tqdm(prompts, desc="Samples")):
        log.info(f"Sample {i:04d}: {prompt[:70]!r}")
        sample = generate_sample(
            model, tokenizer, prompt, config, device, h_idxs, a_idxs, capture_attn
        )
        meta = {
            "sample_index": i,
            "prompt": prompt,
            "prompt_token_len": sample["prompt_len"],
            "num_generated_tokens": sample["num_generated_tokens"],
            "model_name": config["model"]["name"],
            "layer_indices_hidden": h_idxs,
            "layer_indices_attn": a_idxs if capture_attn else [],
            "num_distance_bins": config["capture"]["num_distance_bins"],
            "temperature": config["generation"]["temperature"],
            "max_new_tokens": config["generation"]["max_new_tokens"],
            "attention_captured": capture_attn,
        }
        save_sample(sample, raw_dir / f"sample_{i:04d}.safetensors", meta)
        log.info(f"  → {sample['num_generated_tokens']} tokens saved")

    log.info(f"Generation complete. Raw captures: {raw_dir}/")


if __name__ == "__main__":
    cfg = sys.argv[1] if len(sys.argv) > 1 else "config.yaml"
    main(cfg)
