"""
Paired statistical analysis for the four-policy AdaptiveFaultTolerantRL ablation.

Input
-----
results/final_100_ablation/raw_episode_metrics.csv

Design
------
Every policy is evaluated on the same episode seeds. Therefore comparisons
between policies are paired by (condition, episode).

Primary continuous endpoints:
    - post_failure_survival_steps
    - post_velocity_mean
    - episode_length
    - cumulative_reward

Primary binary endpoint:
    - full-horizon success (success == 1)

Comparisons:
    - V14 vs Matched Baseline PPO
    - V14 vs Stage-1-only
    - V14 vs Stage-2-only

Tests:
    Continuous:
        * paired t-test
        * Wilcoxon signed-rank test (primary non-parametric test)
        * Cohen's dz
        * mean paired difference with 95% CI
        * median paired difference
    Binary:
        * exact two-sided McNemar test
        * success-rate difference
        * paired discordant counts

Multiple testing:
    Holm correction is applied separately within each endpoint family
    across the 12 V14 comparisons (3 policy comparisons x 4 fault conditions)
    for the primary p-value of that endpoint.

Outputs
-------
results/final_100_ablation/statistical_tests.csv
results/final_100_ablation/statistical_binary_tests.csv
results/final_100_ablation/statistical_paper_table.csv
results/final_100_ablation/statistical_config.txt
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


DEFAULT_INPUT = (
    "results/final_100_ablation/raw_episode_metrics.csv"
)

DEFAULT_OUTPUT = (
    "results/final_100_ablation"
)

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
    (
        "post_failure_survival_steps",
        "Post-failure survival steps",
    ),
    (
        "post_velocity_mean",
        "Post-failure mean velocity",
    ),
    (
        "episode_length",
        "Episode length",
    ),
    (
        "cumulative_reward",
        "Cumulative reward",
    ),
]

BINARY_ENDPOINT = (
    "success",
    "Full-horizon success",
)


# =============================================================================
# CSV
# =============================================================================

def write_rows(
    path: Path,
    rows: List[Dict],
) -> None:
    if not rows:
        return

    path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    with path.open(
        "w",
        newline="",
        encoding="utf-8",
    ) as f:
        writer = csv.DictWriter(
            f,
            fieldnames=list(rows[0].keys()),
        )
        writer.writeheader()
        writer.writerows(rows)


# =============================================================================
# HELPERS
# =============================================================================

def normal_mean_ci(
    differences: np.ndarray,
) -> tuple[float, float]:
    n = len(differences)

    if n == 0:
        return 0.0, 0.0

    mean = float(np.mean(differences))

    if n == 1:
        return mean, mean

    sd = float(np.std(
        differences,
        ddof=1,
    ))

    half = (
        stats.t.ppf(
            0.975,
            df=n - 1,
        )
        * sd
        / math.sqrt(n)
    )

    return (
        mean - half,
        mean + half,
    )


def cohens_dz(
    differences: np.ndarray,
) -> float:
    if len(differences) < 2:
        return float("nan")

    sd = float(
        np.std(
            differences,
            ddof=1,
        )
    )

    if sd == 0.0:
        if float(np.mean(differences)) == 0.0:
            return 0.0
        return float("inf") if np.mean(differences) > 0 else float("-inf")

    return float(
        np.mean(differences) / sd
    )


def rank_biserial_from_differences(
    differences: np.ndarray,
) -> float:
    """
    Rank-biserial correlation for paired differences.

    Zero differences are removed. Positive and negative absolute differences
    receive ranks. The effect is:
        (W_plus - W_minus) / (W_plus + W_minus)
    """
    d = np.asarray(
        differences,
        dtype=float,
    )

    d = d[d != 0]

    if len(d) == 0:
        return 0.0

    ranks = stats.rankdata(
        np.abs(d),
        method="average",
    )

    w_plus = float(
        ranks[d > 0].sum()
    )

    w_minus = float(
        ranks[d < 0].sum()
    )

    total = w_plus + w_minus

    if total == 0.0:
        return 0.0

    return float(
        (w_plus - w_minus) / total
    )


def safe_wilcoxon(
    differences: np.ndarray,
) -> tuple[float, float]:
    d = np.asarray(
        differences,
        dtype=float,
    )

    if len(d) == 0:
        return float("nan"), float("nan")

    nonzero = d[d != 0]

    if len(nonzero) == 0:
        return 0.0, 1.0

    try:
        result = stats.wilcoxon(
            d,
            zero_method="wilcox",
            alternative="two-sided",
            method="auto",
        )

        return (
            float(result.statistic),
            float(result.pvalue),
        )

    except ValueError:
        return float("nan"), float("nan")


def exact_mcnemar_pvalue(
    b: int,
    c: int,
) -> float:
    """
    Exact two-sided McNemar p-value.

    b = V14 success, other policy failure
    c = V14 failure, other policy success
    """
    n = b + c

    if n == 0:
        return 1.0

    k = min(b, c)

    # Under H0, b ~ Binomial(n, 0.5).
    lower = stats.binom.cdf(
        k,
        n,
        0.5,
    )

    # Two-sided exact probability.
    p = min(
        1.0,
        2.0 * lower,
    )

    return float(p)


def holm_adjust(
    p_values: Sequence[float],
) -> List[float]:
    """
    Holm-Bonferroni step-down adjustment.
    NaN values remain NaN.
    """
    p = np.asarray(
        p_values,
        dtype=float,
    )

    adjusted = np.full(
        p.shape,
        np.nan,
        dtype=float,
    )

    valid = np.isfinite(p)

    if not np.any(valid):
        return adjusted.tolist()

    indices = np.where(valid)[0]

    order = indices[
        np.argsort(p[valid])
    ]

    m = len(order)
    running = 0.0

    for rank, idx in enumerate(order):
        candidate = (
            (m - rank)
            * p[idx]
        )

        running = max(
            running,
            candidate,
        )

        adjusted[idx] = min(
            1.0,
            running,
        )

    return adjusted.tolist()


# =============================================================================
# CONTINUOUS TESTS
# =============================================================================

def analyze_continuous(
    df: pd.DataFrame,
    output_conditions: Sequence[str],
) -> List[Dict]:

    rows = []

    for condition in output_conditions:

        for other_key, other_name in COMPARISONS:

            v14 = df[
                (
                    (df["policy_key"] == "v14")
                    & (df["condition"] == condition)
                )
            ].copy()

            other = df[
                (
                    (df["policy_key"] == other_key)
                    & (df["condition"] == condition)
                )
            ].copy()

            merged = v14.merge(
                other,
                on=[
                    "condition",
                    "episode",
                    "episode_seed",
                ],
                suffixes=(
                    "_v14",
                    "_other",
                ),
                validate="one_to_one",
            )

            for endpoint, label in CONTINUOUS_ENDPOINTS:

                x = merged[
                    f"{endpoint}_v14"
                ].to_numpy(
                    dtype=float
                )

                y = merged[
                    f"{endpoint}_other"
                ].to_numpy(
                    dtype=float
                )

                differences = x - y

                finite = np.isfinite(
                    differences
                )

                differences = differences[
                    finite
                ]

                n = len(differences)

                if n == 0:
                    continue

                mean_difference = float(
                    np.mean(
                        differences
                    )
                )

                median_difference = float(
                    np.median(
                        differences
                    )
                )

                ci_low, ci_high = (
                    normal_mean_ci(
                        differences
                    )
                )

                paired_t_stat = float("nan")
                paired_t_p = float("nan")

                if n >= 2:

                    if np.std(
                        differences,
                        ddof=1,
                    ) == 0.0:

                        if mean_difference == 0.0:
                            paired_t_stat = 0.0
                            paired_t_p = 1.0
                        else:
                            paired_t_stat = (
                                float("inf")
                                if mean_difference > 0
                                else float("-inf")
                            )
                            paired_t_p = 0.0

                    else:

                        t_result = stats.ttest_1samp(
                            differences,
                            popmean=0.0,
                            alternative="two-sided",
                        )

                        paired_t_stat = float(
                            t_result.statistic
                        )

                        paired_t_p = float(
                            t_result.pvalue
                        )

                w_stat, wilcoxon_p = (
                    safe_wilcoxon(
                        differences
                    )
                )

                rows.append(
                    {
                        "condition": condition,
                        "comparison": (
                            f"Fault-Tolerant PPO V14 "
                            f"- {other_name}"
                        ),
                        "other_policy_key": other_key,
                        "endpoint": endpoint,
                        "endpoint_label": label,
                        "n_pairs": n,
                        "v14_mean": float(
                            np.mean(x)
                        ),
                        "other_mean": float(
                            np.mean(y)
                        ),
                        "mean_difference": mean_difference,
                        "median_difference": median_difference,
                        "ci95_low": ci_low,
                        "ci95_high": ci_high,
                        "cohens_dz": cohens_dz(
                            differences
                        ),
                        "rank_biserial": (
                            rank_biserial_from_differences(
                                differences
                            )
                        ),
                        "paired_t_stat": paired_t_stat,
                        "paired_t_p": paired_t_p,
                        "wilcoxon_stat": w_stat,
                        "wilcoxon_p": wilcoxon_p,
                        "wilcoxon_p_holm": np.nan,
                    }
                )

    # Holm correction separately within each continuous endpoint across
    # all 12 condition/comparison combinations.
    for endpoint, _ in CONTINUOUS_ENDPOINTS:

        indices = [
            i
            for i, row in enumerate(rows)
            if row["endpoint"] == endpoint
        ]

        p_values = [
            rows[i]["wilcoxon_p"]
            for i in indices
        ]

        adjusted = holm_adjust(
            p_values
        )

        for i, p_adj in zip(
            indices,
            adjusted,
        ):
            rows[i][
                "wilcoxon_p_holm"
            ] = p_adj

    return rows


# =============================================================================
# BINARY TESTS
# =============================================================================

def analyze_binary(
    df: pd.DataFrame,
    output_conditions: Sequence[str],
) -> List[Dict]:

    rows = []

    for condition in output_conditions:

        for other_key, other_name in COMPARISONS:

            v14 = df[
                (
                    (df["policy_key"] == "v14")
                    & (df["condition"] == condition)
                )
            ].copy()

            other = df[
                (
                    (df["policy_key"] == other_key)
                    & (df["condition"] == condition)
                )
            ].copy()

            merged = v14.merge(
                other,
                on=[
                    "condition",
                    "episode",
                    "episode_seed",
                ],
                suffixes=(
                    "_v14",
                    "_other",
                ),
                validate="one_to_one",
            )

            v14_success = (
                merged["success_v14"]
                .to_numpy(dtype=int)
            )

            other_success = (
                merged["success_other"]
                .to_numpy(dtype=int)
            )

            # Discordant pairs.
            b = int(
                np.sum(
                    (v14_success == 1)
                    & (other_success == 0)
                )
            )

            c = int(
                np.sum(
                    (v14_success == 0)
                    & (other_success == 1)
                )
            )

            n = len(
                v14_success
            )

            v14_rate = float(
                np.mean(
                    v14_success
                )
            )

            other_rate = float(
                np.mean(
                    other_success
                )
            )

            risk_difference = (
                v14_rate
                - other_rate
            )

            p_value = exact_mcnemar_pvalue(
                b,
                c,
            )

            rows.append(
                {
                    "condition": condition,
                    "comparison": (
                        f"Fault-Tolerant PPO V14 "
                        f"- {other_name}"
                    ),
                    "other_policy_key": other_key,
                    "endpoint": "success",
                    "endpoint_label": "Full-horizon success",
                    "n_pairs": n,
                    "v14_success_rate": (
                        100.0 * v14_rate
                    ),
                    "other_success_rate": (
                        100.0 * other_rate
                    ),
                    "risk_difference_percent": (
                        100.0 * risk_difference
                    ),
                    "v14_success_other_failure": b,
                    "v14_failure_other_success": c,
                    "mcnemar_p": p_value,
                    "mcnemar_p_holm": np.nan,
                }
            )

    # Holm correction over the 12 fault-condition/comparison tests.
    indices = list(
        range(len(rows))
    )

    adjusted = holm_adjust(
        [
            rows[i]["mcnemar_p"]
            for i in indices
        ]
    )

    for i, p_adj in zip(
        indices,
        adjusted,
    ):
        rows[i][
            "mcnemar_p_holm"
        ] = p_adj

    return rows


# =============================================================================
# PAPER-READY TABLE
# =============================================================================

def build_paper_table(
    continuous: List[Dict],
    binary: List[Dict],
) -> List[Dict]:

    rows = []

    # Primary comparison focuses on fault conditions.
    for condition in FAULT_CONDITIONS:

        for other_key, other_name in COMPARISONS:

            row = {
                "condition": condition,
                "comparison": (
                    f"V14 - {other_name}"
                ),
            }

            binary_row = next(
                r
                for r in binary
                if (
                    r["condition"] == condition
                    and r["other_policy_key"] == other_key
                )
            )

            row.update(
                {
                    "survival_v14_percent": (
                        binary_row[
                            "v14_success_rate"
                        ]
                    ),
                    "survival_other_percent": (
                        binary_row[
                            "other_success_rate"
                        ]
                    ),
                    "survival_difference_pp": (
                        binary_row[
                            "risk_difference_percent"
                        ]
                    ),
                    "mcnemar_p_holm": (
                        binary_row[
                            "mcnemar_p_holm"
                        ]
                    ),
                    "mcnemar_discordant_v14_yes_other_no": (
                        binary_row[
                            "v14_success_other_failure"
                        ]
                    ),
                    "mcnemar_discordant_v14_no_other_yes": (
                        binary_row[
                            "v14_failure_other_success"
                        ]
                    ),
                }
            )

            for endpoint, label in CONTINUOUS_ENDPOINTS:

                result = next(
                    r
                    for r in continuous
                    if (
                        r["condition"] == condition
                        and r["other_policy_key"] == other_key
                        and r["endpoint"] == endpoint
                    )
                )

                prefix = endpoint

                row[
                    f"{prefix}_mean_difference"
                ] = result[
                    "mean_difference"
                ]

                row[
                    f"{prefix}_ci95_low"
                ] = result[
                    "ci95_low"
                ]

                row[
                    f"{prefix}_ci95_high"
                ] = result[
                    "ci95_high"
                ]

                row[
                    f"{prefix}_cohens_dz"
                ] = result[
                    "cohens_dz"
                ]

                row[
                    f"{prefix}_wilcoxon_p"
                ] = result[
                    "wilcoxon_p"
                ]

                row[
                    f"{prefix}_wilcoxon_p_holm"
                ] = result[
                    "wilcoxon_p_holm"
                ]

            rows.append(row)

    return rows


# =============================================================================
# REPORTING
# =============================================================================

def print_continuous(
    rows: List[Dict],
) -> None:

    print()
    print("=" * 175)
    print("PAIRED CONTINUOUS STATISTICS")
    print("=" * 175)

    print(
        f"{'Condition':<17}"
        f"{'Comparison':<34}"
        f"{'Endpoint':<32}"
        f"{'Mean Δ':>11}"
        f"{'95% CI':>24}"
        f"{'dz':>10}"
        f"{'Wilcoxon p':>14}"
        f"{'Holm p':>14}"
    )

    print("-" * 175)

    for row in rows:

        ci = (
            f"[{row['ci95_low']:.4f}, "
            f"{row['ci95_high']:.4f}]"
        )

        print(
            f"{row['condition']:<17}"
            f"{row['comparison']:<34}"
            f"{row['endpoint_label']:<32}"
            f"{row['mean_difference']:>11.4f}"
            f"{ci:>24}"
            f"{row['cohens_dz']:>10.4f}"
            f"{row['wilcoxon_p']:>14.6g}"
            f"{row['wilcoxon_p_holm']:>14.6g}"
        )

    print("=" * 175)


def print_binary(
    rows: List[Dict],
) -> None:

    print()
    print("=" * 130)
    print("PAIRED BINARY SURVIVAL STATISTICS")
    print("=" * 130)

    print(
        f"{'Condition':<17}"
        f"{'Comparison':<34}"
        f"{'V14 Surv%':>12}"
        f"{'Other Surv%':>14}"
        f"{'Δ pp':>10}"
        f"{'V14 yes/other no':>18}"
        f"{'V14 no/other yes':>20}"
        f"{'McNemar Holm p':>18}"
    )

    print("-" * 130)

    for row in rows:

        print(
            f"{row['condition']:<17}"
            f"{row['comparison']:<34}"
            f"{row['v14_success_rate']:>12.2f}"
            f"{row['other_success_rate']:>14.2f}"
            f"{row['risk_difference_percent']:>10.2f}"
            f"{row['v14_success_other_failure']:>18d}"
            f"{row['v14_failure_other_success']:>20d}"
            f"{row['mcnemar_p_holm']:>18.6g}"
        )

    print("=" * 130)


# =============================================================================
# MAIN
# =============================================================================

def main() -> None:

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--input",
        default=DEFAULT_INPUT,
    )

    parser.add_argument(
        "--output",
        default=DEFAULT_OUTPUT,
    )

    parser.add_argument(
        "--include-healthy",
        action="store_true",
        help=(
            "Also include HEALTHY in statistical test tables. "
            "By default, primary tests focus on fault conditions."
        ),
    )

    args = parser.parse_args()

    input_path = Path(
        args.input
    )

    output_dir = Path(
        args.output
    )

    if not input_path.exists():
        raise FileNotFoundError(
            f"Raw ablation CSV not found: {input_path}"
        )

    output_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    df = pd.read_csv(
        input_path
    )

    required_columns = {
        "policy_key",
        "condition",
        "episode",
        "episode_seed",
        "success",
    }

    for endpoint, _ in CONTINUOUS_ENDPOINTS:
        required_columns.add(
            endpoint
        )

    missing = sorted(
        required_columns
        - set(df.columns)
    )

    if missing:
        raise ValueError(
            "Missing required columns: "
            + ", ".join(missing)
        )

    expected_policies = {
        "baseline",
        "stage1",
        "stage2",
        "v14",
    }

    actual_policies = set(
        df["policy_key"].unique()
    )

    missing_policies = (
        expected_policies
        - actual_policies
    )

    if missing_policies:
        raise ValueError(
            "Missing policies in raw CSV: "
            + ", ".join(
                sorted(missing_policies)
            )
        )

    test_conditions = (
        CONDITIONS
        if args.include_healthy
        else FAULT_CONDITIONS
    )

    # Verify exact pairing.
    for condition in test_conditions:

        for policy_key in expected_policies:

            subset = df[
                (
                    (df["condition"] == condition)
                    & (df["policy_key"] == policy_key)
                )
            ]

            if len(subset) != 100:
                print(
                    f"WARNING: "
                    f"{policy_key}/{condition} has "
                    f"{len(subset)} rows, expected 100."
                )

    continuous = analyze_continuous(
        df,
        test_conditions,
    )

    binary = analyze_binary(
        df,
        test_conditions,
    )

    paper_table = build_paper_table(
        continuous,
        binary,
    )

    write_rows(
        output_dir
        / "statistical_tests.csv",
        continuous,
    )

    write_rows(
        output_dir
        / "statistical_binary_tests.csv",
        binary,
    )

    write_rows(
        output_dir
        / "statistical_paper_table.csv",
        paper_table,
    )

    config_lines = [
        "PAIRED STATISTICAL ANALYSIS",
        "=" * 80,
        f"Input: {input_path}",
        f"Test conditions: {test_conditions}",
        "Pairing: same condition + episode + episode_seed",
        "Primary continuous test: Wilcoxon signed-rank",
        "Secondary continuous test: paired t-test",
        "Binary test: exact two-sided McNemar",
        "Multiple-testing correction: Holm-Bonferroni",
        "All policy comparisons are V14 minus comparator.",
        "",
        "Positive continuous difference means V14 is higher.",
        "Positive survival difference means higher full-horizon survival.",
        "Success means reaching the full 1000-step horizon without termination.",
    ]

    (
        output_dir
        / "statistical_config.txt"
    ).write_text(
        "\n".join(config_lines)
        + "\n",
        encoding="utf-8",
    )

    print_continuous(
        continuous
    )

    print_binary(
        binary
    )

    print()
    print("=" * 100)
    print("SAVED")
    print("=" * 100)

    print(
        output_dir
        / "statistical_tests.csv"
    )

    print(
        output_dir
        / "statistical_binary_tests.csv"
    )

    print(
        output_dir
        / "statistical_paper_table.csv"
    )

    print(
        output_dir
        / "statistical_config.txt"
    )

    print("=" * 100)


if __name__ == "__main__":
    main()
