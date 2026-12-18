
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

SOURCE_NAME = "Infil1"
TARGET_NAME = "Infil2"

DETAILS_FILE = OUTPUT_DIR / "tcp_individual_timing_details.csv"
SUMMARY_FILE = OUTPUT_DIR / "tcp_individual_timing_summary.csv"


# ============================================================
# METRICS
# ============================================================

def calculate_metrics(y_true, scores):
    return {
        "roc_auc": roc_auc_score(y_true, scores),
        "pr_auc": average_precision_score(y_true, scores),
    }


# ============================================================
# MAIN
# ============================================================

def main():
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    results = []

    print("=" * 80)
    print("INDIVIDUAL TIMING FEATURE ABLATION")
    print("=" * 80)
    print(f"Direction: {SOURCE_NAME} -> {TARGET_NAME}")
    print(f"Sampling seeds: {SAMPLE_SEEDS}")

    for seed in SAMPLE_SEEDS:
        print("\n" + "=" * 80)
        print(f"Sampling seed: {seed}")
        print("=" * 80)

        print("Loading source sample...")
        X_source, y_source = load_tcp_sample(
            FILES[SOURCE_NAME],
            seed,
        )

        print("Loading target sample...")
        X_target, y_target = load_tcp_sample(
            FILES[TARGET_NAME],
            seed,
        )

        # Remove exact source-target overlaps.
        X_source, y_source, removed = remove_exact_overlaps(
            X_source,
            y_source,
            X_target,
        )

        feature_groups = get_feature_groups(X_source.columns)

        all_features = feature_groups["baseline_all_features"]
        without_timing = feature_groups["without_timing"]

        timing_features = [
            feature
            for feature in all_features
            if feature not in without_timing
        ]

        print(f"Source rows after overlap removal: {len(X_source):,}")
        print(f"Target rows: {len(X_target):,}")
        print(f"Exact overlaps removed: {removed}")
        print(f"Total features: {len(all_features)}")
        print(f"Timing features: {len(timing_features)}")

        # ----------------------------------------------------
        # Baseline model
        # ----------------------------------------------------

        print("\nTraining baseline model...")

        baseline_scores = fit_and_predict(
            X_source[all_features],
            y_source,
            X_target[all_features],
        )

        baseline_metrics = calculate_metrics(
            y_target,
            baseline_scores,
        )

        print(
            f"Baseline ROC-AUC: {baseline_metrics['roc_auc']:.4f} | "
            f"PR-AUC: {baseline_metrics['pr_auc']:.4f}"
        )

        results.append({
            "sample_seed": seed,
            "removed_feature": "NONE_BASELINE",
            "n_features": len(all_features),
            "roc_auc": baseline_metrics["roc_auc"],
            "pr_auc": baseline_metrics["pr_auc"],
            "roc_auc_difference": 0.0,
            "pr_auc_difference": 0.0,
        })

        # ----------------------------------------------------
        # Remove one timing feature at a time
        # ----------------------------------------------------

        for index, feature_to_remove in enumerate(
            timing_features,
            start=1,
        ):
            selected_features = [
                feature
                for feature in all_features
                if feature != feature_to_remove
            ]

            print(
                f"\n[{index}/{len(timing_features)}] "
                f"Removing: {feature_to_remove}"
            )

            scores = fit_and_predict(
                X_source[selected_features],
                y_source,
                X_target[selected_features],
            )

            metrics = calculate_metrics(
                y_target,
                scores,
            )

            roc_difference = (
                metrics["roc_auc"] - baseline_metrics["roc_auc"]
            )

            pr_difference = (
                metrics["pr_auc"] - baseline_metrics["pr_auc"]
            )

            print(
                f"ROC-AUC: {metrics['roc_auc']:.4f} "
                f"({roc_difference:+.4f}) | "
                f"PR-AUC: {metrics['pr_auc']:.4f} "
                f"({pr_difference:+.4f})"
            )

            results.append({
                "sample_seed": seed,
                "removed_feature": feature_to_remove,
                "n_features": len(selected_features),
                "roc_auc": metrics["roc_auc"],
                "pr_auc": metrics["pr_auc"],
                "roc_auc_difference": roc_difference,
                "pr_auc_difference": pr_difference,
            })

    # ========================================================
    # SAVE DETAILS
    # ========================================================

    details = pd.DataFrame(results)
    details.to_csv(DETAILS_FILE, index=False)

    # ========================================================
    # SUMMARY ACROSS SAMPLING SEEDS
    # ========================================================

    ablation_only = details.loc[
        details["removed_feature"] != "NONE_BASELINE"
    ].copy()

    summary = (
        ablation_only
        .groupby("removed_feature")
        .agg(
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
        .reset_index()
    )

    summary = summary.sort_values(
        "roc_auc_difference_mean",
        ascending=False,
    )

    summary.to_csv(SUMMARY_FILE, index=False)

    # ========================================================
    # PRINT RESULTS
    # ========================================================

    print("\n" + "=" * 110)
    print("INDIVIDUAL TIMING ABLATION SUMMARY")
    print("=" * 110)

    print(
        summary.to_string(
            index=False,
            float_format=lambda value: f"{value:+.4f}",
        )
    )

    print("\nPositive seeds means the metric improved after removing the feature.")
    print("For example, 5/5 means improvement in every sampling repetition.")

    print("\nSaved files:")
    print(DETAILS_FILE)
    print(SUMMARY_FILE)

    print("\nExperiment completed.")


if __name__ == "__main__":
    main()
