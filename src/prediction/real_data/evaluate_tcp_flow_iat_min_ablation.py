
from pathlib import Path

import numpy as np
import pandas as pd

from sklearn.metrics import roc_auc_score, average_precision_score

from compare_infiltration_feature_engineering import (
    FILES,
    OUTPUT_DIR,
)

from evaluate_tcp_sampling_stability import (
    SAMPLE_SEEDS,
    load_tcp_sample,
    remove_exact_overlaps,
    get_feature_groups,
    fit_and_predict,
)


# ============================================================
# CONFIGURATION
# ============================================================

SPECIAL_FEATURE = "Flow IAT Min"

VARIANTS = [
    "baseline_all_76",
    "without_flow_iat_min",
    "without_all_timing",
    "flow_iat_min_only_from_timing",
]

DETAILS_FILE = OUTPUT_DIR / "tcp_flow_iat_min_ablation_details.csv"
SUMMARY_FILE = OUTPUT_DIR / "tcp_flow_iat_min_ablation_summary.csv"


# ============================================================
# FEATURE VARIANTS
# ============================================================

def build_variants(columns):
    groups = get_feature_groups(columns)

    all_features = groups["baseline_all_features"]
    without_timing = groups["without_timing"]

    timing_features = [
        feature
        for feature in all_features
        if feature not in without_timing
    ]

    if SPECIAL_FEATURE not in all_features:
        raise ValueError(
            f"{SPECIAL_FEATURE} was not found in the dataset"
        )

    # Keep all features except Flow IAT Min.
    without_flow_iat_min = [
        feature
        for feature in all_features
        if feature != SPECIAL_FEATURE
    ]

    # Keep all non-timing features plus Flow IAT Min.
    flow_iat_min_only = (
        without_timing + [SPECIAL_FEATURE]
    )

    return {
        "baseline_all_76": all_features,
        "without_flow_iat_min": without_flow_iat_min,
        "without_all_timing": without_timing,
        "flow_iat_min_only_from_timing": flow_iat_min_only,
    }


# ============================================================
# EVALUATION
# ============================================================

def evaluate_model(
    X_source,
    y_source,
    X_target,
    y_target,
    features,
):
    scores = fit_and_predict(
        X_source[features],
        y_source,
        X_target[features],
    )

    return {
        "roc_auc": roc_auc_score(y_target, scores),
        "pr_auc": average_precision_score(y_target, scores),
    }


def evaluate_direction(
    source_name,
    target_name,
    X_source,
    y_source,
    X_target,
    y_target,
    sample_seed,
):
    X_source, y_source, overlaps_removed = remove_exact_overlaps(
        X_source,
        y_source,
        X_target,
    )

    variants = build_variants(X_source.columns)

    results = []

    print(
        f"\n{source_name} -> {target_name} | "
        f"seed={sample_seed}"
    )
    print(f"Source rows after overlap removal: {len(X_source):,}")
    print(f"Target rows: {len(X_target):,}")
    print(f"Exact overlaps removed: {overlaps_removed}")

    for variant_name, features in variants.items():
        print(
            f"\nTraining {variant_name} "
            f"({len(features)} features)..."
        )

        metrics = evaluate_model(
            X_source,
            y_source,
            X_target,
            y_target,
            features,
        )

        print(
            f"ROC-AUC: {metrics['roc_auc']:.4f} | "
            f"PR-AUC: {metrics['pr_auc']:.4f}"
        )

        results.append({
            "source": source_name,
            "target": target_name,
            "sample_seed": sample_seed,
            "variant": variant_name,
            "n_features": len(features),
            "overlaps_removed": overlaps_removed,
            "roc_auc": metrics["roc_auc"],
            "pr_auc": metrics["pr_auc"],
        })

    return results


# ============================================================
# MAIN
# ============================================================

def main():
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    all_results = []

    print("=" * 90)
    print("FLOW IAT MIN ABLATION EXPERIMENT")
    print("=" * 90)
    print(f"Sampling seeds: {SAMPLE_SEEDS}")
    print(f"Special feature: {SPECIAL_FEATURE}")

    for seed in SAMPLE_SEEDS:
        print("\n" + "=" * 90)
        print(f"SAMPLING SEED: {seed}")
        print("=" * 90)

        print("Loading Infil1...")
        X1, y1 = load_tcp_sample(FILES["Infil1"], seed)

        print("Loading Infil2...")
        X2, y2 = load_tcp_sample(FILES["Infil2"], seed)

        if list(X1.columns) != list(X2.columns):
            raise ValueError("Feature columns differ")

        # Both directions use the same sampled datasets.
        forward = evaluate_direction(
            "Infil1",
            "Infil2",
            X1,
            y1,
            X2,
            y2,
            seed,
        )

        reverse = evaluate_direction(
            "Infil2",
            "Infil1",
            X2,
            y2,
            X1,
            y1,
            seed,
        )

        all_results.extend(forward)
        all_results.extend(reverse)

    # ========================================================
    # SAVE DETAILS
    # ========================================================

    details = pd.DataFrame(all_results)

    # Add paired differences relative to baseline
    baseline = (
        details.loc[
            details["variant"] == "baseline_all_76",
            [
                "source",
                "target",
                "sample_seed",
                "roc_auc",
                "pr_auc",
            ],
        ]
        .rename(columns={
            "roc_auc": "baseline_roc_auc",
            "pr_auc": "baseline_pr_auc",
        })
    )

    details = details.merge(
        baseline,
        on=["source", "target", "sample_seed"],
        how="left",
    )

    details["roc_auc_difference"] = (
        details["roc_auc"] - details["baseline_roc_auc"]
    )

    details["pr_auc_difference"] = (
        details["pr_auc"] - details["baseline_pr_auc"]
    )

    details.to_csv(DETAILS_FILE, index=False)

    # ========================================================
    # SUMMARY
    # ========================================================

    summary = (
        details
        .groupby(
            ["source", "target", "variant", "n_features"],
            as_index=False,
        )
        .agg(
            roc_auc_mean=("roc_auc", "mean"),
            roc_auc_std=("roc_auc", "std"),
            pr_auc_mean=("pr_auc", "mean"),
            pr_auc_std=("pr_auc", "std"),
            roc_auc_difference_mean=(
                "roc_auc_difference", "mean"
            ),
            roc_auc_difference_std=(
                "roc_auc_difference", "std"
            ),
            pr_auc_difference_mean=(
                "pr_auc_difference", "mean"
            ),
            pr_auc_difference_std=(
                "pr_auc_difference", "std"
            ),
            roc_auc_positive_seeds=(
                "roc_auc_difference",
                lambda values: int((values > 0).sum()),
            ),
            pr_auc_positive_seeds=(
                "pr_auc_difference",
                lambda values: int((values > 0).sum()),
            ),
        )
    )

    summary.to_csv(SUMMARY_FILE, index=False)

    # ========================================================
    # PRINT RESULTS
    # ========================================================

    print("\n" + "=" * 120)
    print("FLOW IAT MIN ABLATION SUMMARY")
    print("=" * 120)

    for (source, target), group in summary.groupby(
        ["source", "target"],
        sort=False,
    ):
        print(f"\n{source} -> {target}")

        display_columns = [
            "variant",
            "n_features",
            "roc_auc_mean",
            "roc_auc_std",
            "pr_auc_mean",
            "pr_auc_std",
            "roc_auc_difference_mean",
            "pr_auc_difference_mean",
            "roc_auc_positive_seeds",
            "pr_auc_positive_seeds",
        ]

        print(
            group[display_columns].to_string(
                index=False,
                float_format=lambda value: f"{value:+.4f}",
            )
        )

    print("\nSaved files:")
    print(DETAILS_FILE)
    print(SUMMARY_FILE)

    print("\nExperiment completed.")


if __name__ == "__main__":
    main()
