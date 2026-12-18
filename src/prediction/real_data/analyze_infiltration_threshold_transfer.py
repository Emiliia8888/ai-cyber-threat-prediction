from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from sklearn.impute import SimpleImputer
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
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

TARGET_FPRS = [0.01, 0.02, 0.05, 0.10]

VARIANTS = {
    "baseline_all_76": None,
    "without_flow_iat_min": REMOVED_FEATURE,
}

OUTPUT_DIR = (
    Path(__file__).resolve().parents[3]
    / "reports"
    / "behavior_relabeling_v2"
    / "threshold_transfer"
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


def calculate_metrics(y_true, scores, threshold):
    predictions = (scores >= threshold).astype(int)

    tn, fp, fn, tp = confusion_matrix(
        y_true,
        predictions,
        labels=[0, 1],
    ).ravel()

    return {
        "accuracy": float(accuracy_score(y_true, predictions)),
        "precision": float(
            precision_score(y_true, predictions, zero_division=0)
        ),
        "recall": float(
            recall_score(y_true, predictions, zero_division=0)
        ),
        "f1": float(
            f1_score(y_true, predictions, zero_division=0)
        ),
        "fpr": float(fp / (fp + tn)) if (fp + tn) else np.nan,
        "tn": int(tn),
        "fp": int(fp),
        "fn": int(fn),
        "tp": int(tp),
    }


def select_threshold(y_validation, validation_scores, target_fpr):
    fpr, tpr, thresholds = roc_curve(
        y_validation,
        validation_scores,
        pos_label=1,
        drop_intermediate=False,
    )

    eligible = np.flatnonzero(fpr <= target_fpr)

    if len(eligible) == 0:
        raise RuntimeError(
            f"No threshold satisfies target FPR={target_fpr}"
        )

    best_tpr = np.max(tpr[eligible])
    best_indices = eligible[tpr[eligible] == best_tpr]

    # If recall is tied, choose the lowest threshold that still
    # satisfies the validation FPR constraint.
    best_index = best_indices[
        np.argmin(thresholds[best_indices])
    ]

    return (
        float(thresholds[best_index]),
        float(fpr[best_index]),
        float(tpr[best_index]),
    )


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

    target_X, target_y, overlap_count = remove_exact_overlaps(
        source_X,
        target_X,
        target_y,
    )

    X_train, X_validation, y_train, y_validation = train_test_split(
        source_X,
        source_y,
        test_size=0.20,
        random_state=RANDOM_STATE,
        stratify=source_y,
    )

    print(f"Training rows: {len(X_train)}")
    print(f"Validation rows: {len(X_validation)}")
    print(f"Target rows after overlap removal: {len(target_X)}")
    print(f"Exact overlaps removed: {overlap_count}")

    metric_rows = []
    threshold_rows = []

    for variant_name, removed_feature in VARIANTS.items():
        print(f"\nVariant: {variant_name}")

        X_train_variant = X_train.copy()
        X_validation_variant = X_validation.copy()
        X_target_variant = target_X.copy()

        if removed_feature is not None:
            if removed_feature not in X_train_variant.columns:
                raise KeyError(f"Feature not found: {removed_feature}")

            for frame in (
                X_train_variant,
                X_validation_variant,
                X_target_variant,
            ):
                frame.drop(columns=[removed_feature], inplace=True)

        imputer = SimpleImputer(strategy="median")

        X_train_imputed = imputer.fit_transform(X_train_variant)
        X_validation_imputed = imputer.transform(
            X_validation_variant
        )
        X_target_imputed = imputer.transform(X_target_variant)

        model = build_models()["XGBoost"]
        model.fit(X_train_imputed, y_train)

        positive_index = list(model.classes_).index(1)

        validation_scores = model.predict_proba(
            X_validation_imputed
        )[:, positive_index]

        target_scores = model.predict_proba(
            X_target_imputed
        )[:, positive_index]

        validation_roc_auc = roc_auc_score(
            y_validation,
            validation_scores,
        )
        validation_pr_auc = average_precision_score(
            y_validation,
            validation_scores,
        )
        target_roc_auc = roc_auc_score(target_y, target_scores)
        target_pr_auc = average_precision_score(
            target_y,
            target_scores,
        )

        for target_fpr in TARGET_FPRS:
            threshold, validation_fpr, validation_recall = (
                select_threshold(
                    y_validation,
                    validation_scores,
                    target_fpr,
                )
            )

            validation_metrics = calculate_metrics(
                y_validation,
                validation_scores,
                threshold,
            )
            target_metrics = calculate_metrics(
                target_y,
                target_scores,
                threshold,
            )

            threshold_rows.append({
                "sample_seed": seed,
                "feature_variant": variant_name,
                "target_fpr": target_fpr,
                "selected_threshold": threshold,
                "validation_fpr": validation_fpr,
                "validation_recall": validation_recall,
                "validation_roc_auc": validation_roc_auc,
                "validation_pr_auc": validation_pr_auc,
                "n_validation": len(y_validation),
                "n_target": len(target_y),
                "n_exact_overlaps": overlap_count,
                "n_features": X_train_variant.shape[1],
            })

            for dataset_name, metrics in (
                ("Infil2_validation", validation_metrics),
                ("Infil1_test", target_metrics),
            ):
                metric_rows.append({
                    "sample_seed": seed,
                    "feature_variant": variant_name,
                    "target_fpr": target_fpr,
                    "selected_threshold": threshold,
                    "dataset": dataset_name,
                    "roc_auc": (
                        validation_roc_auc
                        if dataset_name == "Infil2_validation"
                        else target_roc_auc
                    ),
                    "pr_auc": (
                        validation_pr_auc
                        if dataset_name == "Infil2_validation"
                        else target_pr_auc
                    ),
                    **metrics,
                })

            print(
                f"Target FPR={target_fpr:.0%} | "
                f"threshold={threshold:.6f} | "
                f"validation FPR={validation_metrics['fpr']:.4f} | "
                f"Infil1 FPR={target_metrics['fpr']:.4f} | "
                f"Infil1 Recall={target_metrics['recall']:.4f}"
            )

    return metric_rows, threshold_rows


def main():
    all_metric_rows = []
    all_threshold_rows = []

    print("=" * 80)
    print("INFILTRATION THRESHOLD TRANSFER ANALYSIS")
    print("=" * 80)
    print(f"Direction: {SOURCE_NAME} -> {TARGET_NAME}")
    print(f"Seeds: {SAMPLE_SEEDS}")
    print(f"Target FPRs: {TARGET_FPRS}")
    print(f"Output directory: {OUTPUT_DIR}")

    for seed in SAMPLE_SEEDS:
        metric_rows, threshold_rows = run_one_seed(seed)
        all_metric_rows.extend(metric_rows)
        all_threshold_rows.extend(threshold_rows)

    metrics_df = pd.DataFrame(all_metric_rows)
    thresholds_df = pd.DataFrame(all_threshold_rows)

    summary_df = (
        metrics_df
        .groupby(
            ["feature_variant", "target_fpr", "dataset"]
        )[
            [
                "selected_threshold",
                "accuracy",
                "precision",
                "recall",
                "f1",
                "fpr",
                "roc_auc",
                "pr_auc",
            ]
        ]
        .agg(["mean", "std"])
        .reset_index()
    )

    metrics_path = OUTPUT_DIR / "threshold_transfer_metrics.csv"
    thresholds_path = OUTPUT_DIR / "selected_thresholds.csv"
    summary_path = OUTPUT_DIR / "threshold_transfer_summary.csv"

    metrics_df.to_csv(metrics_path, index=False)
    thresholds_df.to_csv(thresholds_path, index=False)
    summary_df.to_csv(summary_path, index=False)

    print("\n" + "=" * 80)
    print("THRESHOLD TRANSFER COMPLETED")
    print("=" * 80)

    print("\nINFIL1 TEST MEAN METRICS:")
    print(
        metrics_df[metrics_df["dataset"] == "Infil1_test"]
        .groupby(["feature_variant", "target_fpr"])[
            ["fpr", "recall", "precision", "f1"]
        ]
        .mean()
        .round(6)
        .to_string()
    )

    print("\nSAVED FILES:")
    print(metrics_path)
    print(thresholds_path)
    print(summary_path)


if __name__ == "__main__":
    main()
