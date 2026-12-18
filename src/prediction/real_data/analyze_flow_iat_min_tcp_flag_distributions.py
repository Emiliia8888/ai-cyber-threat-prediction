
from __future__ import annotations

import numpy as np
import pandas as pd

from scipy.stats import mannwhitneyu

from evaluate_tcp_sampling_stability import SAMPLE_SEEDS

from analyze_infiltration_fp_common_rows import (
    OUTPUT_DIR,
    ASSIGNMENTS_FILE,
    PROFILES_FILE,
    BASELINE,
    ABLATION,
    REMOVED_FEATURE,
    OVERLAP_POLICIES,
    get_variant_rows,
    get_usable_features,
)


# ---------------------------------------------------------
# Output
# ---------------------------------------------------------

OUTPUT_DIR_TCP_FLAGS = (
    OUTPUT_DIR.parent
    / "fp_cluster_flow_iat_tcp_flag_distributions"
)

DETAIL_FILE = (
    OUTPUT_DIR_TCP_FLAGS
    / "tcp_flag_distribution_details.csv"
)

SUMMARY_FILE = (
    OUTPUT_DIR_TCP_FLAGS
    / "tcp_flag_distribution_summary.csv"
)


# ---------------------------------------------------------
# Configuration
# ---------------------------------------------------------

THRESHOLD = 1000.0

TCP_FLAG_FEATURES = [
    "ECE Flag Count",
    "RST Flag Count",
]


# ---------------------------------------------------------
# Statistics
# ---------------------------------------------------------

def cliffs_delta(x, y):
    """
    Cliff's delta:
    P(x > y) - P(x < y).
    Positive values indicate larger values in x.
    """

    x = np.asarray(x)
    y = np.asarray(y)

    if len(x) == 0 or len(y) == 0:
        return np.nan

    comparisons = (
        x[:, None] - y[None, :]
    )

    return float(
        (
            np.sum(comparisons > 0)
            - np.sum(comparisons < 0)
        )
        / (len(x) * len(y))
    )


def describe_group(values):
    values = np.asarray(values, dtype=float)

    return {
        "n": len(values),
        "zero_count": int((values == 0).sum()),
        "zero_fraction": float(
            (values == 0).mean()
        ),
        "nonzero_count": int(
            (values > 0).sum()
        ),
        "nonzero_fraction": float(
            (values > 0).mean()
        ),
        "mean": float(np.mean(values)),
        "std": float(np.std(values)),
        "median": float(np.median(values)),
        "q25": float(
            np.quantile(values, 0.25)
        ),
        "q75": float(
            np.quantile(values, 0.75)
        ),
        "maximum": float(np.max(values)),
    }


def benjamini_hochberg(p_values):
    """
    Benjamini-Hochberg FDR correction.
    """

    p_values = np.asarray(
        p_values,
        dtype=float,
    )

    n = len(p_values)

    order = np.argsort(p_values)
    ranked = p_values[order]

    adjusted = (
        ranked * n
        / np.arange(1, n + 1)
    )

    adjusted = np.minimum.accumulate(
        adjusted[::-1]
    )[::-1]

    adjusted = np.clip(
        adjusted,
        0,
        1,
    )

    result = np.empty(n)
    result[order] = adjusted

    return result


# ---------------------------------------------------------
# Main analysis
# ---------------------------------------------------------

def run():

    output_files = (
        DETAIL_FILE,
        SUMMARY_FILE,
    )

    if any(path.exists() for path in output_files):
        raise FileExistsError(
            "TCP flag distribution output already exists. "
            "Refusing to overwrite."
        )

    for path in (
        ASSIGNMENTS_FILE,
        PROFILES_FILE,
    ):
        if not path.is_file():
            raise FileNotFoundError(path)

    assignments = pd.read_csv(
        ASSIGNMENTS_FILE
    )

    profiles = pd.read_csv(
        PROFILES_FILE
    )

    detail_results = []

    for seed in SAMPLE_SEEDS:

        print("\n" + "=" * 65)
        print(f"SEED {seed}")
        print("=" * 65)

        for policy in OVERLAP_POLICIES:

            print(f"\nPolicy: {policy}")

            baseline = get_variant_rows(
                assignments,
                seed,
                BASELINE,
                policy,
            )

            ablation = get_variant_rows(
                assignments,
                seed,
                ABLATION,
                policy,
            )

            ablation_ids = set(
                ablation["target_row_id"]
            )

            common_ids = baseline.loc[
                baseline["target_row_id"].isin(
                    ablation_ids
                ),
                "target_row_id",
            ].tolist()

            if len(common_ids) == 0:
                print("Skipping: no common rows")
                continue

            baseline_features = get_usable_features(
                profiles,
                seed,
                BASELINE,
                policy,
            )

            ablation_features = get_usable_features(
                profiles,
                seed,
                ABLATION,
                policy,
            )

            common_features = (
                set(baseline_features)
                & set(ablation_features)
            )

            missing_flags = [
                feature
                for feature in TCP_FLAG_FEATURES
                if feature not in common_features
            ]

            if missing_flags:
                print(
                    "Skipping unavailable flags: "
                    + ", ".join(missing_flags)
                )
                continue

            rows = (
                baseline
                .set_index("target_row_id")
                .loc[common_ids]
            )

            flow_iat_min = rows[
                REMOVED_FEATURE
            ].to_numpy(dtype=float)

            if (
                not np.isfinite(flow_iat_min).all()
                or (flow_iat_min < 0).any()
            ):
                raise ValueError(
                    "Invalid Flow IAT Min values"
                )

            y = (
                flow_iat_min > THRESHOLD
            ).astype(int)

            print(
                f"Common FPs: {len(rows)}; "
                f"low: {(y == 0).sum()}; "
                f"high: {(y == 1).sum()}"
            )

            for feature in TCP_FLAG_FEATURES:

                values = rows[
                    feature
                ].to_numpy(dtype=float)

                if (
                    not np.isfinite(values).all()
                    or (values < 0).any()
                ):
                    raise ValueError(
                        f"Invalid values in {feature}"
                    )

                low = values[y == 0]
                high = values[y == 1]

                low_stats = describe_group(low)
                high_stats = describe_group(high)

                test = mannwhitneyu(
                    low,
                    high,
                    alternative="two-sided",
                )

                delta = cliffs_delta(
                    high,
                    low,
                )

                print(
                    f"{feature}: "
                    f"low median={low_stats['median']:.3f}; "
                    f"high median={high_stats['median']:.3f}; "
                    f"Cliff's delta={delta:.4f}; "
                    f"p={test.pvalue:.6g}"
                )

                result = {
                    "sample_seed": seed,
                    "overlap_policy": policy,
                    "feature": feature,
                    "threshold": THRESHOLD,
                    "n_low": len(low),
                    "n_high": len(high),
                    "low_zero_fraction": (
                        low_stats["zero_fraction"]
                    ),
                    "high_zero_fraction": (
                        high_stats["zero_fraction"]
                    ),
                    "low_nonzero_fraction": (
                        low_stats["nonzero_fraction"]
                    ),
                    "high_nonzero_fraction": (
                        high_stats["nonzero_fraction"]
                    ),
                    "low_mean": low_stats["mean"],
                    "high_mean": high_stats["mean"],
                    "low_median": low_stats["median"],
                    "high_median": high_stats["median"],
                    "low_q25": low_stats["q25"],
                    "high_q25": high_stats["q25"],
                    "low_q75": low_stats["q75"],
                    "high_q75": high_stats["q75"],
                    "low_maximum": low_stats["maximum"],
                    "high_maximum": high_stats["maximum"],
                    "cliffs_delta_high_vs_low": delta,
                    "mannwhitney_u": float(test.statistic),
                    "p_value": float(test.pvalue),
                }

                detail_results.append(result)

    if not detail_results:
        raise RuntimeError(
            "No TCP flag distribution results produced"
        )

    detail_df = pd.DataFrame(
        detail_results
    )

    # FDR correction across all feature/seed/policy tests.
    detail_df["p_value_fdr"] = (
        benjamini_hochberg(
            detail_df["p_value"].to_numpy()
        )
    )

    detail_df["fdr_significant"] = (
        detail_df["p_value_fdr"] < 0.05
    )

    summary_df = (
        detail_df
        .groupby("feature")
        .agg(
            n_evaluations=("p_value", "count"),
            mean_low_zero_fraction=(
                "low_zero_fraction",
                "mean",
            ),
            mean_high_zero_fraction=(
                "high_zero_fraction",
                "mean",
            ),
            mean_low_median=(
                "low_median",
                "mean",
            ),
            mean_high_median=(
                "high_median",
                "mean",
            ),
            mean_cliffs_delta=(
                "cliffs_delta_high_vs_low",
                "mean",
            ),
            median_cliffs_delta=(
                "cliffs_delta_high_vs_low",
                "median",
            ),
            fdr_significant_tests=(
                "fdr_significant",
                "sum",
            ),
            mean_fdr_p=(
                "p_value_fdr",
                "mean",
            ),
        )
        .reset_index()
    )

    OUTPUT_DIR_TCP_FLAGS.mkdir(
        parents=True,
        exist_ok=True,
    )

    detail_df.to_csv(
        DETAIL_FILE,
        index=False,
        mode="x",
    )

    summary_df.to_csv(
        SUMMARY_FILE,
        index=False,
        mode="x",
    )

    print("\n" + "=" * 65)
    print("TCP FLAG DISTRIBUTION SUMMARY")
    print("=" * 65)

    print(
        summary_df.to_string(
            index=False
        )
    )

    print(f"\nCreated: {DETAIL_FILE}")
    print(f"Created: {SUMMARY_FILE}")

    print(
        "\nTCP FLAG DISTRIBUTION ANALYSIS COMPLETED"
    )


if __name__ == "__main__":
    run()
