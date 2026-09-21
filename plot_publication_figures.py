#!/usr/bin/env python3
"""
Publication-quality plotting for AdaptiveFaultTolerantRL 100-episode evaluation.

Input
-----
results/final_100_ablation/raw_episode_metrics.csv

The script uses episode-level raw data, not summary tables, so all error bars and
front/rear pooled analyses are recomputed directly from the frozen evaluation.

Outputs
-------
publication_figures/
    fig1_fault_survival_rate.png/.pdf
    fig2_post_failure_velocity.png/.pdf
    fig3_post_failure_survival_steps.png/.pdf
    fig4_front_vs_rear_survival.png/.pdf
    fig5_reward_and_episode_length.png/.pdf
    figure_data/*.csv

The plots intentionally avoid hard-coded colors/styles so they remain easy to
edit for a target journal template.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt


POLICY_ORDER = [
    "Matched Baseline PPO",
    "Stage-1-only",
    "Stage-2-only",
    "Fault-Tolerant PPO V14",
]

CONDITION_ORDER = [
    "FRONT_LEFT",
    "FRONT_RIGHT",
    "REAR_LEFT",
    "REAR_RIGHT",
]

DISPLAY_CONDITION = {
    "FRONT_LEFT": "FL",
    "FRONT_RIGHT": "FR",
    "REAR_LEFT": "RL",
    "REAR_RIGHT": "RR",
}

DISPLAY_POLICY = {
    "Matched Baseline PPO": "Baseline PPO",
    "Stage-1-only": "Stage-1-only",
    "Stage-2-only": "Stage-2-only",
    "Fault-Tolerant PPO V14": "Fault-Tolerant PPO V14",
}

POLICY_HATCHES = ["", "//", "\\\\", "xx"]


# -----------------------------------------------------------------------------
# Statistics
# -----------------------------------------------------------------------------


def mean_ci95(series: pd.Series) -> tuple[float, float, float]:
    x = pd.to_numeric(series, errors="coerce").dropna().to_numpy(float)
    if x.size == 0:
        return np.nan, np.nan, np.nan
    mean = float(x.mean())
    if x.size == 1:
        return mean, mean, mean
    half = 1.96 * float(x.std(ddof=1)) / np.sqrt(x.size)
    return mean, mean - half, mean + half


def wilson(successes: int, n: int) -> tuple[float, float]:
    if n <= 0:
        return np.nan, np.nan
    z = 1.96
    p = successes / n
    den = 1 + z * z / n
    center = (p + z * z / (2 * n)) / den
    margin = (
        z
        * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n))
        / den
    )
    return max(0.0, center - margin), min(1.0, center + margin)


# -----------------------------------------------------------------------------
# Data preparation
# -----------------------------------------------------------------------------


def load_raw(path: Path) -> pd.DataFrame:
    df = pd.read_csv(path)
    required = {
        "model",
        "policy_key",
        "condition",
        "episode",
        "episode_seed",
        "episode_length",
        "fall",
        "success",
        "post_failure_survival_steps",
        "post_velocity_mean",
        "cumulative_reward",
        "post_distance",
    }
    missing = sorted(required - set(df.columns))
    if missing:
        raise ValueError(
            "Input CSV is missing required columns: " + ", ".join(missing)
        )

    df = df.copy()
    for col in [
        "episode_length",
        "fall",
        "success",
        "post_failure_survival_steps",
        "post_velocity_mean",
        "cumulative_reward",
        "post_distance",
        "pre_velocity_mean",
    ]:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce")

    return df


def fault_only(df: pd.DataFrame) -> pd.DataFrame:
    out = df[df["condition"].isin(CONDITION_ORDER)].copy()
    if out.empty:
        raise ValueError("No fault-condition rows found in the raw CSV.")
    return out


def aggregate_condition(df: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for policy in POLICY_ORDER:
        for condition in CONDITION_ORDER:
            g = df[(df["model"] == policy) & (df["condition"] == condition)]
            if g.empty:
                continue
            n = len(g)
            successes = int(g["success"].sum())
            survival_rate = successes / n
            lo, hi = wilson(successes, n)
            post_v_mean, post_v_lo, post_v_hi = mean_ci95(g["post_velocity_mean"])
            post_s_mean, post_s_lo, post_s_hi = mean_ci95(g["post_failure_survival_steps"])
            len_mean, len_lo, len_hi = mean_ci95(g["episode_length"])
            reward_mean, reward_lo, reward_hi = mean_ci95(g["cumulative_reward"])
            post_d_mean, post_d_lo, post_d_hi = mean_ci95(g["post_distance"])
            rows.append(
                {
                    "policy": policy,
                    "condition": condition,
                    "n": n,
                    "success_rate": survival_rate,
                    "success_ci_low": lo,
                    "success_ci_high": hi,
                    "post_velocity_mean": post_v_mean,
                    "post_velocity_ci_low": post_v_lo,
                    "post_velocity_ci_high": post_v_hi,
                    "post_survival_mean": post_s_mean,
                    "post_survival_ci_low": post_s_lo,
                    "post_survival_ci_high": post_s_hi,
                    "episode_length_mean": len_mean,
                    "episode_length_ci_low": len_lo,
                    "episode_length_ci_high": len_hi,
                    "reward_mean": reward_mean,
                    "reward_ci_low": reward_lo,
                    "reward_ci_high": reward_hi,
                    "post_distance_mean": post_d_mean,
                    "post_distance_ci_low": post_d_lo,
                    "post_distance_ci_high": post_d_hi,
                }
            )
    return pd.DataFrame(rows)


def pooled_front_rear(df: pd.DataFrame) -> pd.DataFrame:
    rows = []
    front = {"FRONT_LEFT", "FRONT_RIGHT"}
    rear = {"REAR_LEFT", "REAR_RIGHT"}
    for policy in POLICY_ORDER:
        g_all = df[df["model"] == policy]
        for region, conds in [("Front-leg failure", front), ("Rear-leg failure", rear)]:
            g = g_all[g_all["condition"].isin(conds)]
            if g.empty:
                continue
            n = len(g)
            successes = int(g["success"].sum())
            lo, hi = wilson(successes, n)
            pv, pv_lo, pv_hi = mean_ci95(g["post_velocity_mean"])
            ps, ps_lo, ps_hi = mean_ci95(g["post_failure_survival_steps"])
            rows.append(
                {
                    "policy": policy,
                    "region": region,
                    "n": n,
                    "success_rate": successes / n,
                    "success_ci_low": lo,
                    "success_ci_high": hi,
                    "post_velocity_mean": pv,
                    "post_velocity_ci_low": pv_lo,
                    "post_velocity_ci_high": pv_hi,
                    "post_survival_mean": ps,
                    "post_survival_ci_low": ps_lo,
                    "post_survival_ci_high": ps_hi,
                }
            )
    return pd.DataFrame(rows)


# -----------------------------------------------------------------------------
# Plot helpers
# -----------------------------------------------------------------------------


def save_figure(fig: plt.Figure, out_dir: Path, stem: str) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_dir / f"{stem}.png", dpi=600, bbox_inches="tight")
    fig.savefig(out_dir / f"{stem}.pdf", bbox_inches="tight")
    plt.close(fig)


def grouped_bars(
    table: pd.DataFrame,
    value_col: str,
    low_col: str,
    high_col: str,
    ylabel: str,
    title: str,
    stem: str,
    out_dir: Path,
    percent: bool = False,
    y_min: float | None = None,
    y_max: float | None = None,
) -> None:
    fig, ax = plt.subplots(figsize=(7.2, 4.4))

    x = np.arange(len(CONDITION_ORDER))
    width = 0.19

    for i, policy in enumerate(POLICY_ORDER):
        g = table[table["policy"] == policy].set_index("condition").reindex(CONDITION_ORDER)
        vals = g[value_col].to_numpy(float)
        lo = g[low_col].to_numpy(float)
        hi = g[high_col].to_numpy(float)
        if percent:
            vals *= 100
            lo *= 100
            hi *= 100
        err = np.maximum(0.0, np.vstack([vals - lo, hi - vals]))
        bars = ax.bar(
            x + (i - 1.5) * width,
            vals,
            width,
            yerr=err,
            capsize=3,
            label=DISPLAY_POLICY[policy],
            hatch=POLICY_HATCHES[i],
            edgecolor="black",
            linewidth=0.7,
        )
        for bar in bars:
            bar.set_alpha(0.85)

    ax.set_xticks(x)
    ax.set_xticklabels([DISPLAY_CONDITION[c] for c in CONDITION_ORDER])
    ax.set_xlabel("Complete single-leg failure condition")
    ax.set_ylabel(ylabel)
    ax.set_title(title)
    ax.legend(frameon=False, fontsize=8, ncols=2)
    ax.grid(axis="y", alpha=0.25)
    if y_min is not None or y_max is not None:
        ax.set_ylim(y_min, y_max)
    fig.tight_layout()
    save_figure(fig, out_dir, stem)


def plot_front_rear(table: pd.DataFrame, out_dir: Path) -> None:
    fig, ax = plt.subplots(figsize=(7.2, 4.4))
    regions = ["Front-leg failure", "Rear-leg failure"]
    x = np.arange(len(regions))
    width = 0.19

    for i, policy in enumerate(POLICY_ORDER):
        g = table[table["policy"] == policy].set_index("region").reindex(regions)
        vals = g["success_rate"].to_numpy(float) * 100
        lo = g["success_ci_low"].to_numpy(float) * 100
        hi = g["success_ci_high"].to_numpy(float) * 100
        err = np.maximum(0.0, np.vstack([vals - lo, hi - vals]))
        bars = ax.bar(
            x + (i - 1.5) * width,
            vals,
            width,
            yerr=err,
            capsize=3,
            label=DISPLAY_POLICY[policy],
            hatch=POLICY_HATCHES[i],
            edgecolor="black",
            linewidth=0.7,
        )
        for bar in bars:
            bar.set_alpha(0.85)

    ax.set_xticks(x)
    ax.set_xticklabels(regions)
    ax.set_xlabel("Failure-region grouping")
    ax.set_ylabel("Full-horizon success / survival rate (%)")
    ax.set_title("Front-versus-rear failure response")
    ax.set_ylim(0, 105)
    ax.legend(frameon=False, fontsize=8, ncols=2)
    ax.grid(axis="y", alpha=0.25)
    fig.tight_layout()
    save_figure(fig, out_dir, "fig4_front_vs_rear_survival")


def plot_reward_episode_length(table: pd.DataFrame, out_dir: Path) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(8.8, 3.8))
    x = np.arange(len(CONDITION_ORDER))
    width = 0.19

    for i, policy in enumerate(POLICY_ORDER):
        g = table[table["policy"] == policy].set_index("condition").reindex(CONDITION_ORDER)
        xpos = x + (i - 1.5) * width

        reward = g["reward_mean"].to_numpy(float)
        rlo = g["reward_ci_low"].to_numpy(float)
        rhi = g["reward_ci_high"].to_numpy(float)
        axes[0].bar(
            xpos,
            reward,
            width,
            yerr=np.vstack([reward - rlo, rhi - reward]),
            capsize=3,
            label=DISPLAY_POLICY[policy],
            hatch=POLICY_HATCHES[i],
            edgecolor="black",
            linewidth=0.7,
        )

        length = g["episode_length_mean"].to_numpy(float)
        llo = g["episode_length_ci_low"].to_numpy(float)
        lhi = g["episode_length_ci_high"].to_numpy(float)
        axes[1].bar(
            xpos,
            length,
            width,
            yerr=np.vstack([length - llo, lhi - length]),
            capsize=3,
            label=DISPLAY_POLICY[policy],
            hatch=POLICY_HATCHES[i],
            edgecolor="black",
            linewidth=0.7,
        )

    for ax, ylabel, title in [
        (axes[0], "Cumulative reward", "Cumulative reward"),
        (axes[1], "Episode length (control steps)", "Episode length"),
    ]:
        ax.set_xticks(x)
        ax.set_xticklabels([DISPLAY_CONDITION[c] for c in CONDITION_ORDER])
        ax.set_xlabel("Complete single-leg failure condition")
        ax.set_ylabel(ylabel)
        ax.set_title(title)
        ax.grid(axis="y", alpha=0.25)

    axes[1].set_ylim(0, 1050)
    axes[1].legend(frameon=False, fontsize=7.5, ncols=2)
    fig.tight_layout()
    save_figure(fig, out_dir, "fig5_reward_and_episode_length")


# -----------------------------------------------------------------------------
# Main
# -----------------------------------------------------------------------------


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--input",
        type=Path,
        default=Path("results/final_100_ablation/raw_episode_metrics.csv"),
        help="Frozen episode-level evaluation CSV.",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("publication_figures"),
        help="Output directory for publication figures and derived CSV tables.",
    )
    args = parser.parse_args()

    df = load_raw(args.input)
    fault = fault_only(df)
    condition_table = aggregate_condition(fault)
    region_table = pooled_front_rear(fault)

    figure_data = args.output / "figure_data"
    figure_data.mkdir(parents=True, exist_ok=True)
    condition_table.to_csv(figure_data / "condition_aggregates.csv", index=False)
    region_table.to_csv(figure_data / "front_rear_aggregates.csv", index=False)

    grouped_bars(
        condition_table,
        value_col="success_rate",
        low_col="success_ci_low",
        high_col="success_ci_high",
        ylabel="Full-horizon success / survival rate (%)",
        title="Full-horizon survival under complete single-leg failure",
        stem="fig1_fault_survival_rate",
        out_dir=args.output,
        percent=True,
        y_min=0,
        y_max=105,
    )

    grouped_bars(
        condition_table,
        value_col="post_velocity_mean",
        low_col="post_velocity_ci_low",
        high_col="post_velocity_ci_high",
        ylabel="Post-failure mean forward velocity (m/s)",
        title="Post-failure locomotion response",
        stem="fig2_post_failure_velocity",
        out_dir=args.output,
        percent=False,
    )

    grouped_bars(
        condition_table,
        value_col="post_survival_mean",
        low_col="post_survival_ci_low",
        high_col="post_survival_ci_high",
        ylabel="Post-failure survival (control steps)",
        title="Post-failure survival duration",
        stem="fig3_post_failure_survival_steps",
        out_dir=args.output,
        percent=False,
        y_min=0,
        y_max=800,
    )

    plot_front_rear(region_table, args.output)
    plot_reward_episode_length(condition_table, args.output)

    # A machine-readable manifest helps reproduce exactly which source and
    # grouping produced the figures.
    manifest = pd.DataFrame(
        {
            "source_csv": [str(args.input.resolve())],
            "rows": [len(df)],
            "policies_present": ["; ".join(sorted(df["model"].dropna().unique()))],
            "conditions_present": ["; ".join(sorted(df["condition"].dropna().unique()))],
        }
    )
    manifest.to_csv(figure_data / "figure_manifest.csv", index=False)

    print("Publication figures written to:", args.output.resolve())
    print("Source rows:", len(df))
    print("Condition table:", (figure_data / "condition_aggregates.csv").resolve())
    print("Front/rear table:", (figure_data / "front_rear_aggregates.csv").resolve())


if __name__ == "__main__":
    main()
