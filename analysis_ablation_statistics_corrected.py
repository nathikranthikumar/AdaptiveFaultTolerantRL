#!/usr/bin/env python3
"""
Corrected paired statistical analysis for the four-policy
AdaptiveFaultTolerantRL ablation.

Input:
    results/final_100_ablation/raw_episode_metrics.csv

The original analysis script is intentionally left unchanged.

Key analysis rules:
- Pair policies by (condition, episode, episode_seed).
- Full-horizon binary success: retain all matched episodes.
- Post-failure survival steps, episode length, and cumulative reward:
  retain all matched episodes, including pre-injection terminations.
- Post-failure velocity in fault conditions: retain only matched pairs for
  which BOTH policies reached and received the injected failure
  (fault_applied == 1), then apply a pairwise finite-value mask.
- For every continuous endpoint, calculate both policy means and all paired
  statistics from exactly the same pairwise finite sample.
- Binary risk-difference CI: paired episode bootstrap percentile CI.
- Exact two-sided McNemar test and Holm correction are retained.

Default output:
    results/final_100_ablation/corrected_statistics/
"""

from __future__ import annotations

import argparse
import csv
import math
from pathlib import Path
from typing import Dict, List, Sequence

import numpy as np
import pandas as pd
from scipy import stats


DEFAULT_INPUT = "results/final_100_ablation/raw_episode_metrics.csv"
DEFAULT_OUTPUT = "results/final_100_ablation/corrected_statistics"

CONDITIONS = [
    "HEALTHY",
    "FRONT_LEFT",
    "FRONT_RIGHT",
    "REAR_LEFT",
    "REAR_RIGHT",
]

FAULT_CONDITIONS = [
    "FRONT_LEFT",
    "FRONT_RIGHT",
    "REAR_LEFT",
    "REAR_RIGHT",
]

POLICY_NAMES = {
    "baseline": "Matched Baseline PPO",
    "stage1": "Stage-1-only",
    "stage2": "Stage-2-only",
    "v14": "Fault-Tolerant PPO V14",
}

COMPARISONS = [
    ("baseline", "Matched Baseline PPO"),
    ("stage1", "Stage-1-only"),
    ("stage2", "Stage-2-only"),
]

CONTINUOUS_ENDPOINTS = [
    ("post_failure_survival_steps", "Post-failure survival steps"),
    ("post_velocity_mean", "Post-failure mean velocity"),
    ("episode_length", "Episode length"),
    ("cumulative_reward", "Cumulative reward"),
]

BINARY_ENDPOINT = ("success", "Full-horizon success")

BOOTSTRAP_RESAMPLES = 50_000
BOOTSTRAP_SEED = 20261228
BOOTSTRAP_CI_LEVEL = 0.95


def write_rows(path: Path, rows: List[Dict]) -> None:
    if not rows:
        raise ValueError(f"Refusing to write an empty result table: {path}")
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def normal_mean_ci(differences: np.ndarray) -> tuple[float, float]:
    d = np.asarray(differences, dtype=float)
    n = len(d)
    if n == 0:
        return float("nan"), float("nan")
    mean = float(np.mean(d))
    if n == 1:
        return mean, mean
    sd = float(np.std(d, ddof=1))
    if sd == 0.0:
        return mean, mean
    half = float(stats.t.ppf(0.975, df=n - 1) * sd / math.sqrt(n))
    return mean - half, mean + half


def cohens_dz(differences: np.ndarray) -> float:
    d = np.asarray(differences, dtype=float)
    if len(d) < 2:
        return float("nan")
    sd = float(np.std(d, ddof=1))
    if sd == 0.0:
        if float(np.mean(d)) == 0.0:
            return 0.0
        return float("nan")
    return float(np.mean(d) / sd)


def rank_biserial_from_differences(differences: np.ndarray) -> float:
    d = np.asarray(differences, dtype=float)
    d = d[d != 0]
    if len(d) == 0:
        return 0.0
    ranks = stats.rankdata(np.abs(d), method="average")
    w_plus = float(ranks[d > 0].sum())
    w_minus = float(ranks[d < 0].sum())
    total = w_plus + w_minus
    return 0.0 if total == 0.0 else float((w_plus - w_minus) / total)


def safe_wilcoxon(differences: np.ndarray) -> tuple[float, float]:
    d = np.asarray(differences, dtype=float)
    if len(d) == 0:
        return float("nan"), float("nan")
    if np.all(d == 0):
        return 0.0, 1.0
    try:
        result = stats.wilcoxon(
            d, zero_method="wilcox", alternative="two-sided", method="auto"
        )
        return float(result.statistic), float(result.pvalue)
    except ValueError:
        return float("nan"), float("nan")


def exact_mcnemar_pvalue(b: int, c: int) -> float:
    """Exact two-sided McNemar p-value; b and c are discordant pair counts."""
    n = b + c
    if n == 0:
        return 1.0
    return float(min(1.0, 2.0 * stats.binom.cdf(min(b, c), n, 0.5)))


def holm_adjust(p_values: Sequence[float]) -> List[float]:
    """Holm-Bonferroni adjustment; NaNs remain NaN."""
    p = np.asarray(p_values, dtype=float)
    adjusted = np.full(p.shape, np.nan, dtype=float)
    valid = np.isfinite(p)
    if not np.any(valid):
        return adjusted.tolist()

    indices = np.where(valid)[0]
    order = indices[np.argsort(p[valid])]
    m = len(order)
    running = 0.0
    for rank, idx in enumerate(order):
        running = max(running, (m - rank) * p[idx])
        adjusted[idx] = min(1.0, running)
    return adjusted.tolist()


def paired_bootstrap_mean_ci(
    paired_differences: np.ndarray,
    *,
    resamples: int = BOOTSTRAP_RESAMPLES,
    seed: int = BOOTSTRAP_SEED,
    confidence: float = BOOTSTRAP_CI_LEVEL,
    batch_size: int = 2_000,
) -> tuple[float, float]:
    """
    Percentile CI for the paired mean difference.

    Each resampled row is a matched episode difference, so the policy pairing
    is preserved. Chunking bounds memory use.
    """
    d = np.asarray(paired_differences, dtype=float)
    if d.ndim != 1 or len(d) == 0:
        return float("nan"), float("nan")
    if not np.all(np.isfinite(d)):
        raise ValueError("Bootstrap input contains non-finite paired differences.")
    if resamples < 1:
        raise ValueError("Bootstrap resamples must be positive.")

    rng = np.random.default_rng(seed)
    boot_means = np.empty(resamples, dtype=float)
    n = len(d)

    start = 0
    while start < resamples:
        count = min(batch_size, resamples - start)
        indices = rng.integers(0, n, size=(count, n))
        boot_means[start:start + count] = d[indices].mean(axis=1)
        start += count

    alpha = 1.0 - confidence
    low, high = np.quantile(boot_means, [alpha / 2.0, 1.0 - alpha / 2.0])
    return float(low), float(high)


def merge_policy_pairs(
    df: pd.DataFrame, condition: str, other_key: str
) -> pd.DataFrame:
    v14 = df[
        (df["policy_key"] == "v14") & (df["condition"] == condition)
    ].copy()
    other = df[
        (df["policy_key"] == other_key) & (df["condition"] == condition)
    ].copy()

    keys = ["condition", "episode", "episode_seed"]
    if v14.duplicated(keys).any() or other.duplicated(keys).any():
        raise ValueError(
            f"Duplicate pairing keys for {condition}: v14 or {other_key}."
        )

    merged = v14.merge(
        other,
        on=keys,
        suffixes=("_v14", "_other"),
        validate="one_to_one",
        how="inner",
    )
    if len(merged) != 100:
        raise ValueError(
            f"Expected 100 matched pairs for {condition}, v14 vs {other_key}; "
            f"found {len(merged)}. Check episode/seed alignment."
        )
    return merged


def analyze_continuous(
    df: pd.DataFrame, output_conditions: Sequence[str]
) -> List[Dict]:
    rows: List[Dict] = []

    for condition in output_conditions:
        for other_key, other_name in COMPARISONS:
            merged = merge_policy_pairs(df, condition, other_key)

            for endpoint, label in CONTINUOUS_ENDPOINTS:
                x_all = merged[f"{endpoint}_v14"].to_numpy(dtype=float)
                y_all = merged[f"{endpoint}_other"].to_numpy(dtype=float)

                n_matched = len(merged)
                n_before_injection_excluded = 0

                # Only post-failure velocity in fault conditions requires
                # successful injection in BOTH members of a matched pair.
                if endpoint == "post_velocity_mean" and condition in FAULT_CONDITIONS:
                    if (
                        "fault_applied_v14" not in merged.columns
                        or "fault_applied_other" not in merged.columns
                    ):
                        raise ValueError(
                            "The raw CSV must contain fault_applied to analyse "
                            "post-failure velocity correctly."
                        )
                    reached_both = (
                        (merged["fault_applied_v14"].to_numpy(dtype=int) == 1)
                        & (merged["fault_applied_other"].to_numpy(dtype=int) == 1)
                    )
                    n_before_injection_excluded = int((~reached_both).sum())
                else:
                    reached_both = np.ones(n_matched, dtype=bool)

                # Pairwise finite mask: both policy means and every paired
                # statistic below use precisely this same subset.
                finite_both = np.isfinite(x_all) & np.isfinite(y_all)
                valid = reached_both & finite_both
                x = x_all[valid]
                y = y_all[valid]
                differences = x - y
                n = len(differences)

                if n == 0:
                    raise ValueError(
                        f"No valid paired observations for {condition}, "
                        f"{endpoint}, V14 vs {other_key}."
                    )

                mean_difference = float(np.mean(differences))
                median_difference = float(np.median(differences))
                ci_low, ci_high = normal_mean_ci(differences)

                paired_t_stat = float("nan")
                paired_t_p = float("nan")
                if n >= 2:
                    sd = float(np.std(differences, ddof=1))
                    if sd == 0.0:
                        if mean_difference == 0.0:
                            paired_t_stat, paired_t_p = 0.0, 1.0
                        else:
                            paired_t_stat = (
                                float("inf") if mean_difference > 0
                                else float("-inf")
                            )
                            paired_t_p = 0.0
                    else:
                        t_result = stats.ttest_1samp(
                            differences, popmean=0.0, alternative="two-sided"
                        )
                        paired_t_stat = float(t_result.statistic)
                        paired_t_p = float(t_result.pvalue)

                w_stat, wilcoxon_p = safe_wilcoxon(differences)

                rows.append({
                    "condition": condition,
                    "comparison": f"Fault-Tolerant PPO V14 - {other_name}",
                    "other_policy_key": other_key,
                    "endpoint": endpoint,
                    "endpoint_label": label,
                    "n_matched_pairs": n_matched,
                    "n_pairs_excluded_pre_injection": n_before_injection_excluded,
                    "n_pairs_excluded_nonfinite": int((reached_both & ~finite_both).sum()),
                    "n_pairs": n,
                    "v14_mean": float(np.mean(x)),
                    "other_mean": float(np.mean(y)),
                    "mean_difference": mean_difference,
                    "median_difference": median_difference,
                    "ci95_low": ci_low,
                    "ci95_high": ci_high,
                    "cohens_dz": cohens_dz(differences),
                    "rank_biserial": rank_biserial_from_differences(differences),
                    "paired_t_stat": paired_t_stat,
                    "paired_t_p": paired_t_p,
                    "wilcoxon_stat": w_stat,
                    "wilcoxon_p": wilcoxon_p,
                    "wilcoxon_p_holm": np.nan,
                })

    # Holm correction separately within each continuous endpoint family.
    for endpoint, _ in CONTINUOUS_ENDPOINTS:
        indices = [i for i, row in enumerate(rows) if row["endpoint"] == endpoint]
        adjusted = holm_adjust([rows[i]["wilcoxon_p"] for i in indices])
        for i, p_adj in zip(indices, adjusted):
            rows[i]["wilcoxon_p_holm"] = p_adj

    return rows


def analyze_binary(
    df: pd.DataFrame, output_conditions: Sequence[str]
) -> List[Dict]:
    rows: List[Dict] = []
    bootstrap_index = 0

    for condition in output_conditions:
        for other_key, other_name in COMPARISONS:
            merged = merge_policy_pairs(df, condition, other_key)
            v14_success = merged["success_v14"].to_numpy(dtype=int)
            other_success = merged["success_other"].to_numpy(dtype=int)

            if not np.isin(v14_success, [0, 1]).all():
                raise ValueError("success_v14 must contain only binary 0/1 values.")
            if not np.isin(other_success, [0, 1]).all():
                raise ValueError("success_other must contain only binary 0/1 values.")

            b = int(np.sum((v14_success == 1) & (other_success == 0)))
            c = int(np.sum((v14_success == 0) & (other_success == 1)))
            n = len(v14_success)

            v14_rate = float(np.mean(v14_success))
            other_rate = float(np.mean(other_success))
            paired_differences = v14_success - other_success
            risk_difference = float(np.mean(paired_differences))

            # Distinct deterministic seed for each condition/comparison.
            bootstrap_seed = BOOTSTRAP_SEED + bootstrap_index
            bootstrap_index += 1
            ci_low, ci_high = paired_bootstrap_mean_ci(
                paired_differences,
                resamples=BOOTSTRAP_RESAMPLES,
                seed=bootstrap_seed,
            )

            rows.append({
                "condition": condition,
                "comparison": f"Fault-Tolerant PPO V14 - {other_name}",
                "other_policy_key": other_key,
                "endpoint": BINARY_ENDPOINT[0],
                "endpoint_label": BINARY_ENDPOINT[1],
                "n_pairs": n,
                "v14_successes": int(v14_success.sum()),
                "other_successes": int(other_success.sum()),
                "v14_success_rate": 100.0 * v14_rate,
                "other_success_rate": 100.0 * other_rate,
                "risk_difference_percent": 100.0 * risk_difference,
                "risk_difference_ci95_low_pp": 100.0 * ci_low,
                "risk_difference_ci95_high_pp": 100.0 * ci_high,
                "bootstrap_resamples": BOOTSTRAP_RESAMPLES,
                "bootstrap_seed": bootstrap_seed,
                "v14_success_other_failure": b,
                "v14_failure_other_success": c,
                "mcnemar_p": exact_mcnemar_pvalue(b, c),
                "mcnemar_p_holm": np.nan,
            })

    # Holm correction over the selected condition/comparison family.
    indices = list(range(len(rows)))
    adjusted = holm_adjust([rows[i]["mcnemar_p"] for i in indices])
    for i, p_adj in zip(indices, adjusted):
        rows[i]["mcnemar_p_holm"] = p_adj

    return rows


def build_paper_table(
    continuous: List[Dict], binary: List[Dict]
) -> List[Dict]:
    rows: List[Dict] = []
    for condition in FAULT_CONDITIONS:
        for other_key, other_name in COMPARISONS:
            row = {
                "condition": condition,
                "comparison": f"V14 - {other_name}",
            }
            binary_row = next(
                r for r in binary
                if r["condition"] == condition and r["other_policy_key"] == other_key
            )
            row.update({
                "survival_v14_percent": binary_row["v14_success_rate"],
                "survival_other_percent": binary_row["other_success_rate"],
                "survival_difference_pp": binary_row["risk_difference_percent"],
                "survival_difference_ci95_low_pp": binary_row["risk_difference_ci95_low_pp"],
                "survival_difference_ci95_high_pp": binary_row["risk_difference_ci95_high_pp"],
                "mcnemar_p_holm": binary_row["mcnemar_p_holm"],
                "mcnemar_discordant_v14_yes_other_no": binary_row["v14_success_other_failure"],
                "mcnemar_discordant_v14_no_other_yes": binary_row["v14_failure_other_success"],
            })

            for endpoint, _ in CONTINUOUS_ENDPOINTS:
                result = next(
                    r for r in continuous
                    if (
                        r["condition"] == condition
                        and r["other_policy_key"] == other_key
                        and r["endpoint"] == endpoint
                    )
                )
                row[f"{endpoint}_n_pairs"] = result["n_pairs"]
                row[f"{endpoint}_v14_mean"] = result["v14_mean"]
                row[f"{endpoint}_other_mean"] = result["other_mean"]
                row[f"{endpoint}_mean_difference"] = result["mean_difference"]
                row[f"{endpoint}_ci95_low"] = result["ci95_low"]
                row[f"{endpoint}_ci95_high"] = result["ci95_high"]
                row[f"{endpoint}_cohens_dz"] = result["cohens_dz"]
                row[f"{endpoint}_wilcoxon_p"] = result["wilcoxon_p"]
                row[f"{endpoint}_wilcoxon_p_holm"] = result["wilcoxon_p_holm"]
            rows.append(row)
    return rows


def print_continuous(rows: List[Dict]) -> None:
    print("\n" + "=" * 170)
    print("PAIRED CONTINUOUS STATISTICS")
    print("=" * 170)
    print(
        f"{'Condition':<15}{'Comparator':<11}{'Endpoint':<31}"
        f"{'n':>6}{'V14 mean':>13}{'Other mean':>13}"
        f"{'Mean Δ':>12}{'95% CI':>25}{'Holm p':>13}"
    )
    print("-" * 170)
    for row in rows:
        ci = f"[{row['ci95_low']:.4f}, {row['ci95_high']:.4f}]"
        print(
            f"{row['condition']:<15}{row['other_policy_key']:<11}"
            f"{row['endpoint_label']:<31}{row['n_pairs']:>6d}"
            f"{row['v14_mean']:>13.4f}{row['other_mean']:>13.4f}"
            f"{row['mean_difference']:>12.4f}{ci:>25}"
            f"{row['wilcoxon_p_holm']:>13.6g}"
        )
    print("=" * 170)


def print_binary(rows: List[Dict]) -> None:
    print("\n" + "=" * 150)
    print("PAIRED BINARY SURVIVAL STATISTICS")
    print("=" * 150)
    print(
        f"{'Condition':<15}{'Comparator':<11}{'V14 %':>9}{'Other %':>10}"
        f"{'Δ pp':>9}{'95% paired bootstrap CI (pp)':>31}"
        f"{'b':>7}{'c':>7}{'Holm p':>13}"
    )
    print("-" * 150)
    for row in rows:
        ci = (
            f"[{row['risk_difference_ci95_low_pp']:.2f}, "
            f"{row['risk_difference_ci95_high_pp']:.2f}]"
        )
        print(
            f"{row['condition']:<15}{row['other_policy_key']:<11}"
            f"{row['v14_success_rate']:>9.2f}{row['other_success_rate']:>10.2f}"
            f"{row['risk_difference_percent']:>9.2f}{ci:>31}"
            f"{row['v14_success_other_failure']:>7d}"
            f"{row['v14_failure_other_success']:>7d}"
            f"{row['mcnemar_p_holm']:>13.6g}"
        )
    print("=" * 150)


def main() -> None:
    global BOOTSTRAP_RESAMPLES, BOOTSTRAP_SEED
    parser = argparse.ArgumentParser(
        description="Corrected paired statistical analysis for the four-policy ablation."
    )
    parser.add_argument("--input", default=DEFAULT_INPUT)
    parser.add_argument("--output", default=DEFAULT_OUTPUT)
    parser.add_argument(
        "--include-healthy",
        action="store_true",
        help="Also include HEALTHY in statistical test tables.",
    )
    parser.add_argument(
        "--bootstrap-resamples",
        type=int,
        default=BOOTSTRAP_RESAMPLES,
        help=f"Paired bootstrap resamples (default: {BOOTSTRAP_RESAMPLES}).",
    )
    parser.add_argument(
        "--bootstrap-seed",
        type=int,
        default=BOOTSTRAP_SEED,
        help=f"Base random seed for paired bootstrap (default: {BOOTSTRAP_SEED}).",
    )
    args = parser.parse_args()

    if args.bootstrap_resamples < 1:
        raise ValueError("--bootstrap-resamples must be positive.")

    input_path = Path(args.input)
    output_dir = Path(args.output)
    if not input_path.exists():
        raise FileNotFoundError(f"Raw ablation CSV not found: {input_path}")

    df = pd.read_csv(input_path)
    required_columns = {
        "policy_key", "condition", "episode", "episode_seed", "success",
        "fault_applied",
    }
    for endpoint, _ in CONTINUOUS_ENDPOINTS:
        required_columns.add(endpoint)
    missing = sorted(required_columns - set(df.columns))
    if missing:
        raise ValueError("Missing required columns: " + ", ".join(missing))

    expected_policies = {"baseline", "stage1", "stage2", "v14"}
    actual_policies = set(df["policy_key"].unique())
    missing_policies = expected_policies - actual_policies
    if missing_policies:
        raise ValueError("Missing policies: " + ", ".join(sorted(missing_policies)))

    test_conditions = CONDITIONS if args.include_healthy else FAULT_CONDITIONS

    # Strictly validate 100 unique episodes and matched episode/seed identities.
    for condition in test_conditions:
        for policy_key in expected_policies:
            subset = df[
                (df["condition"] == condition) & (df["policy_key"] == policy_key)
            ]
            if len(subset) != 100:
                raise ValueError(
                    f"{policy_key}/{condition}: expected 100 rows, found {len(subset)}."
                )
            if subset.duplicated(["episode", "episode_seed"]).any():
                raise ValueError(
                    f"Duplicate episode/seed pairs for {policy_key}/{condition}."
                )

    # Set bootstrap parameters for this run.
    BOOTSTRAP_RESAMPLES = args.bootstrap_resamples
    BOOTSTRAP_SEED = args.bootstrap_seed

    continuous = analyze_continuous(df, test_conditions)
    binary = analyze_binary(df, test_conditions)
    paper_table = build_paper_table(continuous, binary)

    output_dir.mkdir(parents=True, exist_ok=True)
    write_rows(output_dir / "statistical_tests.csv", continuous)
    write_rows(output_dir / "statistical_binary_tests.csv", binary)
    write_rows(output_dir / "statistical_paper_table.csv", paper_table)

    config_lines = [
        "CORRECTED PAIRED STATISTICAL ANALYSIS",
        "=" * 80,
        f"Input: {input_path}",
        f"Output directory: {output_dir}",
        f"Test conditions: {test_conditions}",
        "Pairing: same condition + episode + episode_seed",
        "All binary success comparisons retain all 100 matched episodes.",
        "Post-failure velocity in fault conditions includes only pairs where",
        "both policies have fault_applied == 1, followed by a pairwise finite mask.",
        "Other continuous endpoints retain all matched episodes, followed by",
        "a pairwise finite-value mask.",
        "Both policy means and all paired statistics use the same endpoint-specific pairs.",
        "Continuous CI: paired t-based 95% confidence interval of mean difference.",
        "Primary continuous test: Wilcoxon signed-rank.",
        "Secondary continuous test: paired t-test.",
        "Binary test: exact two-sided McNemar.",
        "Binary risk-difference CI: paired episode-bootstrap percentile 95% CI.",
        f"Bootstrap resamples: {BOOTSTRAP_RESAMPLES}",
        f"Bootstrap base seed: {BOOTSTRAP_SEED}",
        "Bootstrap unit: matched episode pair (resample paired differences).",
        "Multiple-testing correction: Holm-Bonferroni separately within each endpoint family.",
        "All policy comparisons are V14 minus comparator.",
        "Positive continuous difference means V14 is higher.",
        "Positive survival difference means V14 has a higher full-horizon success rate.",
        "Success means reaching the full 1000-step horizon without termination.",
        "Pre-injection terminations remain failures in the binary endpoint and",
        "contribute zero post-failure survival steps; they are excluded only from",
        "post-failure velocity comparisons when either policy did not reach injection.",
        "Episode length and post-failure survival steps are related endpoints;",
        "they should not be interpreted as independent evidence.",
        "Cumulative reward was calculated using the corrected failure-trigger step (250), aligned with the actual injected fault.",
    ]
    (output_dir / "statistical_config.txt").write_text(
        "\n".join(config_lines) + "\n", encoding="utf-8"
    )

    print_continuous(continuous)
    print_binary(binary)
    print("\nSaved corrected outputs:")
    for filename in (
        "statistical_tests.csv",
        "statistical_binary_tests.csv",
        "statistical_paper_table.csv",
        "statistical_config.txt",
    ):
        print(output_dir / filename)


if __name__ == "__main__":
    main()
