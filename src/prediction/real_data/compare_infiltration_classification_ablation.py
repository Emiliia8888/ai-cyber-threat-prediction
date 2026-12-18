from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from sklearn.impute import SimpleImputer
from sklearn.model_selection import train_test_split

from evaluate_tcp_sampling_stability import (
    EXCLUDED_COLUMNS,
    FILES,
    SAMPLE_SEEDS,
    load_tcp_sample,
)

from analyze_infiltration_fp_clusters import (
    CONFIDENT_FP_THRESHOLD,
    CLASSIFICATION_THRESHOLD,
    get_scenario_path,
)

from compare_infiltration_feature_engineering import (
    build_models,
    calculate_metrics,
)


SOURCE_NAME = "Infil2"
TARGET_NAME = "Infil1"

REMOVED_FEATURE = "Flow IAT Min"

RANDOM_STATE = 42

OUTPUT_DIR = (
    Path(__file__).resolve().parents[3]
    / "reports"
    / "behavior_relabeling_v2"
    / "classification_ablation"
)

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


def remove_exact_overlaps(
    source_X: pd.DataFrame,
    target_X: pd.DataFrame,
    target_y: np.ndarray,
):
    source_hashes = set(
        pd.util.hash_pandas_object(
            source_X,
            index=False,
        ).to_numpy()
    )

    target_hashes = pd.util.hash_pandas_object(
        target_X,
        index=False,
    ).to_numpy()

    keep_mask = np.array(
        [value not in source_hashes for value in target_hashes],
        dtype=bool,
    )

    return (
        target_X.loc[keep_mask].reset_index(drop=True),
        target_y[keep_mask],
        int((~keep_mask).sum()),
    )


def run_one_seed(seed: int) -> list[dict]:
    print("\n" + "=" * 80)
    print(f"SEED: {seed}")
    print("=" * 80)

    source_X, source_y = load_tcp_sample(
        get_scenario_path(SOURCE_NAME),
        sample_seed=seed,
    )

    target_X, target_y = load_tcp_sample(
        get_scenario_path(TARGET_NAME),
        sample_seed=seed,
    )

    common_columns = [
        column
        for column in source_X.columns
        if column in target_X.columns
        and column not in EXCLUDED_COLUMNS
    ]

    source_X = source_X[common_columns].copy()
    target_X = target_X[common_columns].copy()

    n_target_before = len(target_X)

    target_X, target_y, overlap_count = remove_exact_overlaps(
        source_X,
        target_X,
        target_y,
    )

    print(f"Target rows before overlap removal: {n_target_before}")
    print(f"Exact overlaps removed: {overlap_count}")
    print(f"Target rows after overlap removal: {len(target_X)}")

    X_train, _, y_train, _ = train_test_split(
        source_X,
        source_y,
        test_size=0.20,
        random_state=RANDOM_STATE,
        stratify=source_y,
    )

    results = []

    variants = {
        "baseline_all_76": None,
        "without_flow_iat_min": REMOVED_FEATURE,
    }

    for variant_name, removed_feature in variants.items():
        print(f"\nVariant: {variant_name}")

        X_train_variant = X_train.copy()
        X_target_variant = target_X.copy()

        if removed_feature is not None:
            if removed_feature not in X_train_variant.columns:
                raise KeyError(
                    f"Feature not found: {removed_feature}"
                )

            X_train_variant = X_train_variant.drop(
                columns=[removed_feature]
            )

            X_target_variant = X_target_variant.drop(
                columns=[removed_feature]
            )

        imputer = SimpleImputer(strategy="median")

        X_train_imputed = imputer.fit_transform(
            X_train_variant
        )

        X_target_imputed = imputer.transform(
            X_target_variant
        )

        model = build_models()["XGBoost"]

        model.fit(
            X_train_imputed,
            y_train,
        )

        positive_index = list(model.classes_).index(1)

        scores = model.predict_proba(
            X_target_imputed
        )[:, positive_index]

        classification_metrics = calculate_metrics(
            target_y,
            scores,
        )

        benign_mask = target_y == 0

        confident_fp_count = int(
            (
                benign_mask
                & (scores >= CONFIDENT_FP_THRESHOLD)
            ).sum()
        )

        benign_count = int(benign_mask.sum())

        result = {
            "source": SOURCE_NAME,
            "target": TARGET_NAME,
            "sample_seed": seed,
            "feature_variant": variant_name,
            "overlap_policy": "overlap_removed",
            "n_target_before_overlap": n_target_before,
            "n_target": len(target_X),
            "n_exact_overlaps": overlap_count,
            "n_features": X_train_variant.shape[1],
            "n_benign": benign_count,
            "n_attack": int((target_y == 1).sum()),
            "classification_threshold": CLASSIFICATION_THRESHOLD,
            "confident_fp_threshold": CONFIDENT_FP_THRESHOLD,
            "n_confident_fp": confident_fp_count,
            "confident_fp_rate": (
                confident_fp_count / benign_count
                if benign_count else np.nan
            ),
            **classification_metrics,
        }

        results.append(result)

        print(f"Features: {result['n_features']}")
        print(f"Accuracy: {result['accuracy']:.6f}")
        print(f"Precision: {result['precision']:.6f}")
        print(f"Recall: {result['recall']:.6f}")
        print(f"F1: {result['f1']:.6f}")
        print(f"FPR: {result['fpr']:.6f}")
        print(f"ROC-AUC: {result['roc_auc']:.6f}")
        print(f"PR-AUC: {result['pr_auc']:.6f}")
        print(f"FP at threshold 0.50: {result['fp']}")
        print(f"Confident FP at threshold 0.90: {confident_fp_count}")

    return results


def build_paired_comparison(
    metrics_df: pd.DataFrame,
) -> pd.DataFrame:
    comparison_rows = []

    metric_names = [
        "accuracy",
        "precision",
        "recall",
        "f1",
        "fpr",
        "roc_auc",
        "pr_auc",
        "tn",
        "fp",
        "fn",
        "tp",
        "n_confident_fp",
        "confident_fp_rate",
    ]

    for metric in metric_names:
        pivot = metrics_df.pivot(
            index="sample_seed",
            columns="feature_variant",
            values=metric,
        )

        for seed in pivot.index:
            baseline = pivot.loc[seed, "baseline_all_76"]
            ablation = pivot.loc[seed, "without_flow_iat_min"]

            comparison_rows.append({
                "sample_seed": seed,
                "metric": metric,
                "baseline": baseline,
                "without_flow_iat_min": ablation,
                "delta_ablation_minus_baseline": (
                    ablation - baseline
                ),
            })

    return pd.DataFrame(comparison_rows)


def main():
    all_results = []

    print("=" * 80)
    print("INFILTRATION CLASSIFICATION ABLATION")
    print("=" * 80)
    print(f"Direction: {SOURCE_NAME} -> {TARGET_NAME}")
    print(f"Seeds: {SAMPLE_SEEDS}")
    print(f"Features removed: {REMOVED_FEATURE}")
    print(f"Classification threshold: {CLASSIFICATION_THRESHOLD}")
    print(f"Confident FP threshold: {CONFIDENT_FP_THRESHOLD}")
    print(f"Output directory: {OUTPUT_DIR}")

    for seed in SAMPLE_SEEDS:
        all_results.extend(run_one_seed(seed))

    metrics_df = pd.DataFrame(all_results)

    metrics_path = OUTPUT_DIR / "classification_metrics.csv"
    metrics_df.to_csv(metrics_path, index=False)

    paired_df = build_paired_comparison(metrics_df)

    paired_path = OUTPUT_DIR / "classification_paired_deltas.csv"
    paired_df.to_csv(paired_path, index=False)

    print("\n" + "=" * 80)
    print("CLASSIFICATION ABLATION COMPLETED")
    print("=" * 80)

    print("\nCLASSIFICATION METRICS:")
    print(
        metrics_df[
            [
                "sample_seed",
                "feature_variant",
                "accuracy",
                "precision",
                "recall",
                "f1",
                "fpr",
                "roc_auc",
                "pr_auc",
                "fp",
                "n_confident_fp",
            ]
        ].to_string(index=False)
    )

    print("\nPAIRED DIFFERENCES: ABLATION - BASELINE")
    print(
        paired_df[
            paired_df["metric"].isin([
                "f1",
                "fpr",
                "fp",
                "n_confident_fp",
                "roc_auc",
                "pr_auc",
            ])
        ].to_string(index=False)
    )

    print(f"\nSaved: {metrics_path}")
    print(f"Saved: {paired_path}")


if __name__ == "__main__":
    main()
