"""
Aggregation harness.

Loads per-sample safetensors captures and computes population-level statistics,
aligned on generation-step position (position 0 = first generated token for each
sample, regardless of prompt length or tokenization).

Token-position alignment: generation-relative (Option A).
  - Samples that ended before a given position are excluded from that position's
    statistics (reported in n_valid_samples). This means counts taper off at the
    tail for heterogeneous completion lengths.

Outputs:
  agg_position_stats.parquet   — one row per (position, layer)
  agg_attention_distance.parquet — one row per (position, layer, distance_bin)
"""
from __future__ import annotations

import json
import logging
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import yaml
from safetensors.torch import load_file
from tqdm import tqdm

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
log = logging.getLogger(__name__)


def load_sample(path: Path) -> tuple[dict[str, torch.Tensor], dict]:
    tensors = load_file(str(path))
    meta = json.loads(path.with_suffix(".json").read_text())
    return tensors, meta


def aggregate(raw_dir: Path, output_dir: Path) -> None:
    sample_paths = sorted(raw_dir.glob("sample_*.safetensors"))
    if not sample_paths:
        raise FileNotFoundError(f"No sample_*.safetensors files found in {raw_dir}")

    log.info(f"Loading {len(sample_paths)} samples...")
    all_tensors: list[dict[str, torch.Tensor]] = []
    all_meta: list[dict] = []
    for p in tqdm(sample_paths, desc="Loading"):
        t, m = load_sample(p)
        all_tensors.append(t)
        all_meta.append(m)

    n_samples = len(all_tensors)
    h_layer_idxs: list[int] = all_meta[0]["layer_indices_hidden"]
    a_layer_idxs: list[int] = all_meta[0]["layer_indices_attn"]
    num_bins: int = all_meta[0]["num_distance_bins"]
    capture_attn: bool = all_meta[0].get("attention_captured", bool(a_layer_idxs))

    gen_lengths = [int(t["token_ids"].shape[0]) for t in all_tensors]
    max_T = max(gen_lengths)
    log.info(
        f"Generation lengths — min:{min(gen_lengths)} max:{max_T} "
        f"mean:{np.mean(gen_lengths):.1f}"
    )

    # ------------------------------------------------------------------
    # Position-level stats: one row per (position, layer)
    # ------------------------------------------------------------------
    log.info("Computing per-position statistics...")
    position_rows: list[dict] = []

    for pos in tqdm(range(max_T), desc="Positions"):
        valid_idx = [i for i in range(n_samples) if pos < gen_lengths[i]]
        n_valid = len(valid_idx)
        if n_valid == 0:
            continue

        # Entropy stats (not layer-dependent; repeated per layer for join convenience)
        entropies_at_pos = np.array(
            [float(all_tensors[i]["entropies"][pos]) for i in valid_idx]
        )
        e_mean = float(entropies_at_pos.mean())
        e_var = float(entropies_at_pos.var()) if n_valid > 1 else 0.0
        e_min = float(entropies_at_pos.min())
        e_max = float(entropies_at_pos.max())

        for l in h_layer_idxs:
            key = f"hidden_l{l}"
            valid_for_l = [i for i in valid_idx if key in all_tensors[i]]
            n_vl = len(valid_for_l)

            if n_vl >= 2:
                # Stack: (n_valid, hidden_size) as float32 for variance computation
                hs = torch.stack(
                    [all_tensors[i][key][pos].float() for i in valid_for_l], dim=0
                )
                # Trace of population covariance = sum of per-dimension variances
                # (unbiased, ddof=1 to match torch default)
                hidden_var_trace = float(hs.var(dim=0).sum())
                hidden_mean_norm = float(hs.norm(dim=-1).mean())
            else:
                hidden_var_trace = 0.0
                hidden_mean_norm = float(
                    all_tensors[valid_for_l[0]][key][pos].float().norm()
                ) if valid_for_l else float("nan")

            position_rows.append({
                "position":          pos,
                "layer":             l,
                "entropy_mean":      e_mean,
                "entropy_variance":  e_var,
                "entropy_min":       e_min,
                "entropy_max":       e_max,
                "n_valid_samples":   n_valid,
                "hidden_var_trace":  hidden_var_trace,
                "hidden_mean_norm":  hidden_mean_norm,
            })

    position_df = pd.DataFrame(position_rows)

    # ------------------------------------------------------------------
    # Attention distance aggregation: one row per (position, layer, bin)
    # ------------------------------------------------------------------
    attn_rows: list[dict] = []

    if capture_attn and a_layer_idxs:
        log.info("Computing attention distance statistics...")
        for pos in tqdm(range(max_T), desc="Attn positions"):
            valid_idx = [i for i in range(n_samples) if pos < gen_lengths[i]]

            for l in a_layer_idxs:
                key = f"attn_dist_l{l}"
                valid_for_l = [i for i in valid_idx if key in all_tensors[i]]
                if not valid_for_l:
                    continue

                # Stack histograms: (n_valid, num_bins)
                hists = np.stack(
                    [all_tensors[i][key][pos].float().numpy() for i in valid_for_l],
                    axis=0,
                )
                mean_h = hists.mean(axis=0)
                std_h = hists.std(axis=0) if len(valid_for_l) > 1 else np.zeros(num_bins)

                for b in range(num_bins):
                    attn_rows.append({
                        "position":        pos,
                        "layer":           l,
                        "distance_bin":    b,
                        "attn_mass_mean":  float(mean_h[b]),
                        "attn_mass_std":   float(std_h[b]),
                        "n_valid_samples": len(valid_for_l),
                    })
    else:
        log.info("Attention capture was disabled during generation — skipping attention aggregation.")

    attn_df = pd.DataFrame(attn_rows) if attn_rows else pd.DataFrame(
        columns=["position", "layer", "distance_bin", "attn_mass_mean", "attn_mass_std", "n_valid_samples"]
    )

    # ------------------------------------------------------------------
    # Save
    # ------------------------------------------------------------------
    output_dir.mkdir(parents=True, exist_ok=True)
    pos_out = output_dir / "agg_position_stats.parquet"
    attn_out = output_dir / "agg_attention_distance.parquet"
    position_df.to_parquet(pos_out, index=False)
    attn_df.to_parquet(attn_out, index=False)

    log.info(f"Position stats:     {len(position_df):,} rows → {pos_out}")
    log.info(f"Attention distance: {len(attn_df):,} rows → {attn_out}")

    # Summary manifest
    manifest = {
        "n_samples": n_samples,
        "max_generation_length": max_T,
        "gen_lengths": gen_lengths,
        "hidden_layers_captured": h_layer_idxs,
        "attn_layers_captured": a_layer_idxs,
        "attention_captured": capture_attn,
        "num_distance_bins": num_bins,
        "model_name": all_meta[0]["model_name"],
    }
    (output_dir / "manifest.json").write_text(json.dumps(manifest, indent=2))
    log.info("Aggregation complete.")


def main(config_path: str = "config.yaml") -> None:
    with open(config_path) as f:
        config = yaml.safe_load(f)
    raw_dir = Path(config["output"]["raw_dir"])
    agg_dir = Path(config["output"]["aggregated_dir"])
    aggregate(raw_dir, agg_dir)


if __name__ == "__main__":
    cfg = sys.argv[1] if len(sys.argv) > 1 else "config.yaml"
    main(cfg)
