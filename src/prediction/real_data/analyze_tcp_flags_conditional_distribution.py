from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

import analyze_tcp_flags_sampling_stability as sampling


# ---------------------------------------------------------
# Configuration
# ---------------------------------------------------------

FLAGS = sampling.base.FLAGS
SAMPLING_SEEDS = sampling.SAMPLING_SEEDS
OUTPUT_DIR = sampling.OUTPUT_DIR

TARGET_NAME = "Flow IAT Min > 1000"

BY_SEED_FILE = (
    "tcp_flags_conditional_distribution_by_seed.csv"
)

SUMMARY_FILE = (
    "tcp_flags_conditional_distribution_summary.csv"
)


# ---------------------------------------------------------
# Conditional distribution analysis
# ---------------------------------------------------------

def analyze_distribution(
    df: pd.DataFrame,
    dataset_name: str,
    sampling_seed: int,
) -> list[dict]:

    results = []

    for flag in FLAGS:

        # Verify that the flag is binary.
        values = set(df[flag].dropna().unique())

        if not values.issubset({0, 1, 0.0, 1.0}):
            raise ValueError(
                f"{dataset_name}: {flag} is not binary: {values}"
            )

        for target_value in [0, 1]:

            group = df.loc[df["target"] == target_value]

            n = len(group)
            positives = int(group[flag].sum())

            if n == 0:
                raise ValueError(
                    f"{dataset_name}: empty target group "
                    f"target={target_value}"
                )

            rate = positives / n

            results.append({
                "sampling_seed": sampling_seed,
                "dataset": dataset_name,
                "flag": flag,
                "target": target_value,
                "target_group": (
                    "Flow_IAT_Min_le_1000"
                    if target_value == 0
                    else "Flow_IAT_Min_gt_1000"
                ),
                "n_rows": n,
                "flag_ones": positives,
                "flag_zeros": n - positives,
                "flag_rate": rate,
            })

    return results


# ---------------------------------------------------------
# Association measures
# ---------------------------------------------------------

def calculate_associations(
    distribution: pd.DataFrame,
) -> pd.DataFrame:

    results = []

    for (seed, dataset, flag), group in distribution.groupby(
        ["sampling_seed", "dataset", "flag"]
    ):

        low = group.loc[group["target"] == 0].iloc[0]
        high = group.loc[group["target"] == 1].iloc[0]

        low_rate = float(low["flag_rate"])
        high_rate = float(high["flag_rate"])

        # Difference in prevalence, expressed in percentage points.
        rate_difference = high_rate - low_rate

        # 2x2 table:
        #                    Flag=1       Flag=0
        # Target=1            a             b
        # Target=0            c             d
        a = int(high["flag_ones"])
        b = int(high["flag_zeros"])
        c = int(low["flag_ones"])
        d = int(low["flag_zeros"])

        # Haldane-Anscombe correction:
        # add 0.5 to all four cells to handle zero counts.
        odds_ratio = (
            ((a + 0.5) * (d + 0.5))
            / ((b + 0.5) * (c + 0.5))
        )

        results.append({
            "sampling_seed": seed,
            "dataset": dataset,
            "flag": flag,
            "n_low_target": int(low["n_rows"]),
            "n_high_target": int(high["n_rows"]),
            "low_target_flag_rate": low_rate,
            "high_target_flag_rate": high_rate,
            "rate_difference": rate_difference,
            "rate_difference_percentage_points": (
                rate_difference * 100
            ),
            "odds_ratio": odds_ratio,
        })

    return pd.DataFrame(results)


# ---------------------------------------------------------
# Main
# ---------------------------------------------------------

def main() -> None:

    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    all_distribution = []

    print("\n=== TCP FLAGS CONDITIONAL DISTRIBUTION ===")
    print(f"Target: {TARGET_NAME}")
    print(f"Flags: {len(FLAGS)}")
    print(f"Sampling seeds: {SAMPLING_SEEDS}")

    for seed in SAMPLING_SEEDS:

        print(
            f"\n{'=' * 65}\n"
            f"SAMPLING SEED: {seed}\n"
            f"{'=' * 65}",
            flush=True,
        )

        for dataset_name, path in sampling.base.FILES.items():

            df = sampling.load_dataset(
                path,
                dataset_name,
                seed,
            )

            distribution = analyze_distribution(
                df,
                dataset_name,
                seed,
            )

            all_distribution.extend(distribution)

    distribution_df = pd.DataFrame(all_distribution)

    association_df = calculate_associations(
        distribution_df
    )

    # Save detailed group-level frequencies.
    by_seed_path = OUTPUT_DIR / BY_SEED_FILE

    distribution_df.to_csv(
        by_seed_path,
        index=False,
        mode="x",
    )

    # Save association measures for every seed.
    association_path = (
        OUTPUT_DIR
        / "tcp_flags_conditional_associations_by_seed.csv"
    )

    association_df.to_csv(
        association_path,
        index=False,
        mode="x",
    )

    # Summarize variability across sampling seeds.
    summary = (
        association_df.groupby(
            ["dataset", "flag"]
        )[
            [
                "low_target_flag_rate",
                "high_target_flag_rate",
                "rate_difference",
                "rate_difference_percentage_points",
                "odds_ratio",
            ]
        ]
        .agg(["mean", "std", "min", "max"])
        .reset_index()
    )

    summary_path = OUTPUT_DIR / SUMMARY_FILE

    summary.to_csv(
        summary_path,
        index=False,
        mode="x",
    )

    # -----------------------------------------------------
    # Console output
    # -----------------------------------------------------

    print("\n=== ASSOCIATION RESULTS BY SAMPLING SEED ===")

    print(
        association_df[
            [
                "sampling_seed",
                "dataset",
                "flag",
                "low_target_flag_rate",
                "high_target_flag_rate",
                "rate_difference_percentage_points",
                "odds_ratio",
            ]
        ].to_string(index=False)
    )

    print("\n=== SUMMARY ACROSS FIVE SAMPLING SEEDS ===")

    display_columns = [
        ("dataset", ""),
        ("flag", ""),
        ("low_target_flag_rate", "mean"),
        ("high_target_flag_rate", "mean"),
        ("rate_difference_percentage_points", "mean"),
        ("rate_difference_percentage_points", "std"),
        ("odds_ratio", "mean"),
    ]

    print(
        summary[display_columns].to_string(index=False)
    )

    print(f"\nSaved detailed frequencies: {by_seed_path}")
    print(f"Saved associations: {association_path}")
    print(f"Saved summary: {summary_path}")

    print(
        "\nCompleted TCP flags conditional distribution analysis.",
        flush=True,
    )


if __name__ == "__main__":
    main()
