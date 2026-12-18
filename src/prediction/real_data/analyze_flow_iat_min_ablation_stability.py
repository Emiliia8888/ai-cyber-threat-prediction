
import numpy as np
import pandas as pd

from pathlib import Path


INPUT_FILE = Path(
    "reports/behavior_relabeling_v2/"
    "flow_iat_min_interaction_ablation_details.csv"
)

OUTPUT_DETAILS = Path(
    "reports/behavior_relabeling_v2/"
    "flow_iat_min_ablation_paired_differences.csv"
)

OUTPUT_SUMMARY = Path(
    "reports/behavior_relabeling_v2/"
    "flow_iat_min_ablation_stability_summary.csv"
)

BOOTSTRAP_REPS = 20000
RANDOM_STATE = 42

BASELINE = "baseline_all_76"
COMPARISON = "without_flow_iat_min"

METRICS = ["roc_auc", "pr_auc", "f1", "fpr"]


def bootstrap_mean_ci(values, rng):
    values = np.asarray(values, dtype=float)
    values = values[np.isfinite(values)]

    if len(values) == 0:
        return np.nan, np.nan, np.nan

    if len(values) == 1:
        return values.mean(), np.nan, np.nan

    indices = rng.integers(
        0,
        len(values),
        size=(BOOTSTRAP_REPS, len(values)),
    )

    bootstrap_means = values[indices].mean(axis=1)

    lower, upper = np.percentile(
        bootstrap_means,
        [2.5, 97.5],
    )

    return values.mean(), lower, upper


def main():
    existing_outputs = [
        output for output in (OUTPUT_DETAILS, OUTPUT_SUMMARY)
        if output.exists()
    ]
    if existing_outputs:
        raise FileExistsError(
            "Refusing to overwrite existing output files: "
            + ", ".join(str(output) for output in existing_outputs)
        )

    if not INPUT_FILE.exists():
        raise FileNotFoundError(INPUT_FILE)

    data = pd.read_csv(INPUT_FILE)

    required = {
        "sampling_seed",
        "direction",
        "variant",
        *METRICS,
    }

    missing = required - set(data.columns)

    if missing:
        raise ValueError(
            f"Missing columns in input CSV: {missing}"
        )

    data = data[
        data["variant"].isin([BASELINE, COMPARISON])
    ].copy()

    if data.empty:
        raise ValueError("No baseline/comparison rows found in input CSV.")

    duplicate_mask = data.duplicated(
        ["sampling_seed", "direction", "variant"],
        keep=False,
    )
    if duplicate_mask.any():
        duplicates = data.loc[
            duplicate_mask,
            ["sampling_seed", "direction", "variant"],
        ].drop_duplicates()
        raise ValueError(
            "Duplicate seed/direction/variant combinations: "
            + duplicates.head(10).to_dict(orient="records").__str__()
        )

    expected_variants = {BASELINE, COMPARISON}
    pair_variants = data.groupby(
        ["sampling_seed", "direction"]
    )["variant"].agg(set)
    incomplete_pairs = pair_variants[
        pair_variants.map(lambda variants: variants != expected_variants)
    ]
    if not incomplete_pairs.empty:
        raise ValueError(
            "Incomplete baseline/comparison pairs: "
            + incomplete_pairs.head(10).to_dict().__str__()
        )

    for metric in METRICS:
        data[metric] = pd.to_numeric(data[metric], errors="coerce")
        if not np.isfinite(data[metric].to_numpy(dtype=float)).all():
            raise ValueError(
                f"Metric {metric!r} contains missing or non-finite values."
            )

    paired = data.pivot(
        index=["sampling_seed", "direction"],
        columns="variant",
        values=METRICS,
    )

    rows = []

    for direction in paired.index.get_level_values(
        "direction"
    ).unique():

        direction_data = paired.xs(
            direction,
            level="direction",
        )

        for metric in METRICS:
            baseline = direction_data[(metric, BASELINE)]
            without_feature = direction_data[
                (metric, COMPARISON)
            ]

            difference = without_feature - baseline

            for seed, base_value, new_value, diff in zip(
                direction_data.index,
                baseline,
                without_feature,
                difference,
            ):
                rows.append({
                    "direction": direction,
                    "sampling_seed": seed,
                    "metric": metric,
                    "baseline": base_value,
                    "without_flow_iat_min": new_value,
                    "difference": diff,
                })

    details = pd.DataFrame(rows)
    details.to_csv(OUTPUT_DETAILS, index=False, mode="x")

    rng = np.random.default_rng(RANDOM_STATE)

    summary_rows = []

    for (direction, metric), group in details.groupby(
        ["direction", "metric"]
    ):
        differences = group["difference"].to_numpy()

        mean_diff, ci_low, ci_high = bootstrap_mean_ci(
            differences,
            rng,
        )

        summary_rows.append({
            "direction": direction,
            "metric": metric,
            "mean_difference": mean_diff,
            "ci_95_low": ci_low,
            "ci_95_high": ci_high,
            "positive_seeds": int(
                np.sum(differences > 0)
            ),
            "negative_seeds": int(
                np.sum(differences < 0)
            ),
            "zero_seeds": int(
                np.sum(differences == 0)
            ),
            "n_seeds": len(differences),
            "seed_difference_std": (
                np.std(differences, ddof=1)
                if len(differences) > 1
                else np.nan
            ),
        })

    summary = pd.DataFrame(summary_rows)
    summary.to_csv(OUTPUT_SUMMARY, index=False, mode="x")

    print("=" * 100)
    print("PAIRED SAMPLING-SEED STABILITY ANALYSIS")
    print("=" * 100)

    for direction in summary["direction"].unique():
        print(f"\n{direction}")

        subset = summary[
            summary["direction"] == direction
        ]

        print(
            subset[
                [
                    "metric",
                    "mean_difference",
                    "ci_95_low",
                    "ci_95_high",
                    "positive_seeds",
                    "negative_seeds",
                    "n_seeds",
                ]
            ].to_string(
                index=False,
                float_format=lambda x: f"{x:+.5f}",
            )
        )

    print("\nSaved:")
    print(OUTPUT_DETAILS)
    print(OUTPUT_SUMMARY)


if __name__ == "__main__":
    main()
