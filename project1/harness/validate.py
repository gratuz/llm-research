"""
Validation plots.

Produces three diagnostic plots from the aggregated statistics:
  1. entropy_curve.png   — mean entropy ± std band across generation positions
  2. hidden_variance_heatmap.png — layer × position heatmap of hidden_var_trace
  3. attention_distance.png — mean attention mass per distance bin, per layer

Also writes:
  transition_candidates.json — positions flagged as candidate phase-transition points
    using two signals:
      (a) entropy_variance z-score > 1.5 (unusual spread across population)
      (b) local maximum of entropy_mean that exceeds mean + 0.5σ (onset of divergence)
"""
from __future__ import annotations

import json
import logging
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import matplotlib.colors as mcolors
import numpy as np
import pandas as pd
import yaml

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
log = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Plot 1: Entropy curve
# ---------------------------------------------------------------------------

def plot_entropy_curve(position_df: pd.DataFrame, plots_dir: Path) -> None:
    # Entropy is not layer-dependent; use the first captured layer to get unique positions
    first_layer = int(position_df["layer"].min())
    df = (
        position_df[position_df["layer"] == first_layer]
        .sort_values("position")
        .reset_index(drop=True)
    )
    positions = df["position"].values
    mean_e = df["entropy_mean"].values
    std_e = np.sqrt(np.maximum(df["entropy_variance"].values, 0.0))
    n_valid = df["n_valid_samples"].values

    fig, axes = plt.subplots(2, 1, figsize=(13, 7), gridspec_kw={"height_ratios": [4, 1]})

    ax = axes[0]
    ax.plot(positions, mean_e, color="steelblue", linewidth=1.5, label="Mean entropy")
    ax.fill_between(
        positions,
        mean_e - std_e,
        mean_e + std_e,
        alpha=0.25,
        color="steelblue",
        label="±1 std (population)",
    )
    ax.set_ylabel("Next-token entropy (nats)")
    ax.set_title("Population entropy over generation steps")
    ax.legend(loc="upper right")
    ax.grid(True, alpha=0.3)

    # Bottom panel: sample count (to visualise where the population thins out)
    ax2 = axes[1]
    ax2.fill_between(positions, 0, n_valid, color="grey", alpha=0.5)
    ax2.set_ylabel("# samples")
    ax2.set_xlabel("Generation step (token position, generation-relative)")
    ax2.set_ylim(0, n_valid.max() * 1.2)
    ax2.grid(True, alpha=0.3)

    plt.tight_layout()
    out = plots_dir / "entropy_curve.png"
    fig.savefig(out, dpi=150)
    plt.close(fig)
    log.info(f"Saved: {out}")


# ---------------------------------------------------------------------------
# Plot 2: Hidden-state variance heatmap
# ---------------------------------------------------------------------------

def plot_hidden_variance_heatmap(position_df: pd.DataFrame, plots_dir: Path) -> None:
    layers = sorted(position_df["layer"].unique())
    positions = sorted(position_df["position"].unique())

    layer_to_row = {l: i for i, l in enumerate(layers)}
    pos_to_col = {p: i for i, p in enumerate(positions)}

    matrix = np.full((len(layers), len(positions)), np.nan, dtype=np.float32)
    for _, row in position_df.iterrows():
        if row["n_valid_samples"] >= 2:
            matrix[layer_to_row[row["layer"]], pos_to_col[row["position"]]] = row["hidden_var_trace"]

    fig, ax = plt.subplots(figsize=(14, 5))
    im = ax.imshow(
        matrix,
        aspect="auto",
        origin="lower",
        cmap="inferno",
        interpolation="nearest",
    )
    plt.colorbar(im, ax=ax, label="Hidden-state variance (trace of population covariance)")
    ax.set_xlabel("Generation step (token position)")
    ax.set_ylabel("Layer index")
    ax.set_yticks(range(len(layers)))
    ax.set_yticklabels(layers, fontsize=8)

    tick_stride = max(1, len(positions) // 20)
    ax.set_xticks(range(0, len(positions), tick_stride))
    ax.set_xticklabels(
        [str(positions[i]) for i in range(0, len(positions), tick_stride)],
        rotation=45, fontsize=7,
    )
    ax.set_title("Population hidden-state variance  (layer × generation step)")
    plt.tight_layout()

    out = plots_dir / "hidden_variance_heatmap.png"
    fig.savefig(out, dpi=150)
    plt.close(fig)
    log.info(f"Saved: {out}")


# ---------------------------------------------------------------------------
# Plot 3: Attention distance curve
# ---------------------------------------------------------------------------

def plot_attention_distance(attn_df: pd.DataFrame, plots_dir: Path) -> None:
    if attn_df.empty:
        log.info("Attention data empty (capture was disabled) — skipping attention-distance plot.")
        return

    layers = sorted(attn_df["layer"].unique())
    # Average over all positions for a position-marginalized overview
    averaged = (
        attn_df.groupby(["layer", "distance_bin"])["attn_mass_mean"]
        .mean()
        .reset_index()
    )

    colors = list(mcolors.TABLEAU_COLORS.values())
    fig, ax = plt.subplots(figsize=(10, 5))

    for i, layer in enumerate(layers):
        sub = averaged[averaged["layer"] == layer].sort_values("distance_bin")
        ax.plot(
            sub["distance_bin"].values,
            sub["attn_mass_mean"].values,
            label=f"Layer {layer}",
            color=colors[i % len(colors)],
            linewidth=1.5,
        )

    ax.set_xlabel("Distance bin (log-spaced; 0 = distance 1, higher = further back)")
    ax.set_ylabel("Mean attention weight per position in bin")
    ax.set_title("Attention mass vs. distance  (averaged over positions and population)")
    ax.legend(loc="upper right", fontsize=8, ncol=2)
    ax.grid(True, alpha=0.3)
    plt.tight_layout()

    out = plots_dir / "attention_distance.png"
    fig.savefig(out, dpi=150)
    plt.close(fig)
    log.info(f"Saved: {out}")


# ---------------------------------------------------------------------------
# Transition candidate detection
# ---------------------------------------------------------------------------

def detect_transition_candidates(
    position_df: pd.DataFrame, agg_dir: Path
) -> None:
    first_layer = int(position_df["layer"].min())
    df = (
        position_df[position_df["layer"] == first_layer]
        .sort_values("position")
        .reset_index(drop=True)
    )

    ev = df["entropy_variance"].values.copy()
    em = df["entropy_mean"].values.copy()
    pos = df["position"].values

    candidates: list[dict] = []
    seen_positions: set[int] = set()

    # Signal 1: entropy-variance z-score spike
    if ev.std() > 1e-8:
        z = (ev - ev.mean()) / ev.std()
        for i, (p, zi) in enumerate(zip(pos, z)):
            if zi > 1.5:
                candidates.append({
                    "position": int(p),
                    "reason": "entropy_variance_spike",
                    "z_score": round(float(zi), 3),
                    "entropy_mean": round(float(em[i]), 4),
                    "entropy_variance": round(float(ev[i]), 4),
                })
                seen_positions.add(int(p))

    # Signal 2: local maximum of mean entropy above mean + 0.5σ
    e_thresh = em.mean() + 0.5 * em.std()
    for i in range(1, len(em) - 1):
        if em[i] > em[i - 1] and em[i] > em[i + 1] and em[i] > e_thresh:
            p = int(pos[i])
            if p not in seen_positions:
                candidates.append({
                    "position": p,
                    "reason": "entropy_local_maximum",
                    "entropy_mean": round(float(em[i]), 4),
                    "entropy_variance": round(float(ev[i]), 4),
                })
                seen_positions.add(p)

    candidates.sort(key=lambda c: c["position"])

    out = {
        "candidate_transition_points": candidates,
        "n_candidates": len(candidates),
        "detection_criteria": {
            "entropy_variance_spike": "z-score of entropy_variance across positions > 1.5",
            "entropy_local_maximum": "local max of entropy_mean exceeding mean + 0.5 std",
        },
    }
    out_path = agg_dir / "transition_candidates.json"
    out_path.write_text(json.dumps(out, indent=2))
    log.info(f"Transition candidates: {len(candidates)} → {out_path}")


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

def main(config_path: str = "config.yaml") -> None:
    with open(config_path) as f:
        config = yaml.safe_load(f)

    agg_dir = Path(config["output"]["aggregated_dir"])
    plots_dir = Path(config["output"]["plots_dir"])
    plots_dir.mkdir(parents=True, exist_ok=True)

    pos_path = agg_dir / "agg_position_stats.parquet"
    attn_path = agg_dir / "agg_attention_distance.parquet"

    if not pos_path.exists():
        raise FileNotFoundError(f"Missing {pos_path}. Run aggregate.py first.")

    position_df = pd.read_parquet(pos_path)
    attn_df = pd.read_parquet(attn_path) if attn_path.exists() else pd.DataFrame()
    log.info(f"Position stats: {len(position_df):,} rows")
    log.info(f"Attention dist: {len(attn_df):,} rows")

    plot_entropy_curve(position_df, plots_dir)
    plot_hidden_variance_heatmap(position_df, plots_dir)
    plot_attention_distance(attn_df, plots_dir)
    detect_transition_candidates(position_df, agg_dir)

    log.info(f"Plots saved to: {plots_dir}/")


if __name__ == "__main__":
    cfg = sys.argv[1] if len(sys.argv) > 1 else "config.yaml"
    main(cfg)
