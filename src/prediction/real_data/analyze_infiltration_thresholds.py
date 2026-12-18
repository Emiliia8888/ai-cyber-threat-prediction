from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from sklearn.impute import SimpleImputer
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
    average_precision_score,
)
from sklearn.model_selection import train_test_split

from evaluate_tcp_sampling_stability import (
    EXCLUDED_COLUMNS,
    SAMPLE_SEEDS,
    load_tcp_sample,
)
from analyze_infiltration_fp_clusters import get_scenario_path
from compare_infiltration_feature_engineering import build_models


SOURCE_NAME = "Infil2"
TARGET_NAME = "Infil1"

REMOVED_FEATURE = "Flow IAT Min"
RANDOM_STATE = 42

THRESHOLDS = np.round(np.arange(0.10, 0.91, 0.05), 2)

OUTPUT_DIR = (
    Path(__file__).resolve().parents[3]
    / "reports"
    / "behavior_relabeling_v2"
    / "threshold_analysis"
)

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


def remove_exact_overlaps(source_X, target_X, target_y):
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


def calculate_threshold_metrics(y_true, scores, threshold):
    y_pred = (scores >= threshold).astype(int)

    tn, fp, fn, tp = confusion_matrix(
        y_true,
        y_pred,
        labels=[0, 1],
    ).ravel()

    return {
        "threshold": float(threshold),
        "accuracy": accuracy_score(y_true, y_pred),
        "precision": precision_score(
            y_true, y_pred, zero_division=0
        ),
        "recall": recall_score(
            y_true, y_pred, zero_division=0
        ),
        "f1": f1_score(
            y_true, y_pred, zero_division=0
        ),
        "fpr": fp / (fp + tn) if (fp + tn) else np.nan,
        "tn": int(tn),
        "fp": int(fp),
        "fn": int(fn),
        "tp": int(tp),
    }


def run_one_seed(seed):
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

    variants = {
        "baseline_all_76": None,
        "without_flow_iat_min": REMOVED_FEATURE,
    }

    probability_rows = []
    metric_rows = []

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

        model.fit(X_train_imputed, y_train)

        positive_index = list(model.classes_).index(1)

        scores = model.predict_proba(
            X_target_imputed
        )[:, positive_index]

        for row_index, (true_label, score) in enumerate(
            zip(target_y, scores)
        ):
            probability_rows.append({
                "sample_seed": seed,
                "feature_variant": variant_name,
                "target_row_index": row_index,
                "y_true": int(true_label),
                "attack_probability": float(score),
            })

        for threshold in THRESHOLDS:
            metrics = calculate_threshold_metrics(
                target_y,
                scores,
                threshold,
            )

            metric_rows.append({
                "sample_seed": seed,
                "feature_variant": variant_name,
                "n_features": X_train_variant.shape[1],
                "n_target": len(target_y),
                "n_exact_overlaps": overlap_count,
                **metrics,
            })

        print(f"Features: {X_train_variant.shape[1]}")
        print(f"ROC-AUC: {roc_auc_score(target_y, scores):.6f}")
        print(
            f"PR-AUC: "
            f"{average_precision_score(target_y, scores):.6f}"
        )

    return probability_rows, metric_rows


def main():
    all_probability_rows = []
    all_metric_rows = []

    print("=" * 80)
    print("INFILTRATION THRESHOLD ANALYSIS")
    print("=" * 80)
    print(f"Direction: {SOURCE_NAME} -> {TARGET_NAME}")
    print(f"Seeds: {SAMPLE_SEEDS}")
    print(f"Thresholds: {THRESHOLDS.tolist()}")
    print(f"Output directory: {OUTPUT_DIR}")

    for seed in SAMPLE_SEEDS:
        probability_rows, metric_rows = run_one_seed(seed)

        all_probability_rows.extend(probability_rows)
        all_metric_rows.extend(metric_rows)

    probabilities_df = pd.DataFrame(all_probability_rows)
    metrics_df = pd.DataFrame(all_metric_rows)

    summary_df = (
        metrics_df
        .groupby(["feature_variant", "threshold"])[
            ["accuracy", "precision", "recall", "f1", "fpr"]
        ]
        .agg(["mean", "std"])
        .reset_index()
    )

    probabilities_path = (
        OUTPUT_DIR / "prediction_probabilities.csv"
    )
    metrics_path = OUTPUT_DIR / "threshold_metrics.csv"
    summary_path = OUTPUT_DIR / "threshold_summary.csv"

    probabilities_df.to_csv(probabilities_path, index=False)
    metrics_df.to_csv(metrics_path, index=False)
    summary_df.to_csv(summary_path, index=False)

    print("\n" + "=" * 80)
    print("THRESHOLD ANALYSIS COMPLETED")
    print("=" * 80)

    print("\nMEAN METRICS BY VARIANT AND THRESHOLD:")

    print(
        metrics_df
        .groupby(["feature_variant", "threshold"])[
            ["f1", "fpr", "recall", "precision"]
        ]
        .mean()
        .round(6)
        .to_string()
    )

    print("\nSAVED FILES:")
    print(probabilities_path)
    print(metrics_path)
    print(summary_path)


if __name__ == "__main__":
    main()
