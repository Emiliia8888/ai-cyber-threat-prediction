
from pathlib import Path
import sys

import numpy as np
import pandas as pd

from sklearn.impute import SimpleImputer
from sklearn.model_selection import GroupShuffleSplit
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)

SCRIPT_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(SCRIPT_DIR))

from evaluate_infiltration_tcp_transfer import (
    FILES,
    load_tcp_scenario,
)
from compare_infiltration_feature_engineering import (
    build_models,
    OUTPUT_DIR,
)

VALIDATION_SIZE = 0.25
TARGET_FPRS = [0.05, 0.10]
SEEDS = [42, 123, 2024, 7, 99]


def choose_threshold_for_fpr(y_true, probabilities, target_fpr):
    benign_probabilities = probabilities[y_true == 0]

    if len(benign_probabilities) == 0:
        raise ValueError("Validation set has no benign samples.")

    allowed_fp = int(np.floor(target_fpr * len(benign_probabilities)))
    sorted_scores = np.sort(benign_probabilities)[::-1]

    if allowed_fp >= len(sorted_scores):
        return float("-inf")

    cutoff = sorted_scores[allowed_fp]
    return float(np.nextafter(cutoff, np.inf))


def calculate_metrics(y_true, probabilities, threshold):
    predictions = (probabilities >= threshold).astype(int)

    tn, fp, fn, tp = confusion_matrix(
        y_true, predictions, labels=[0, 1]
    ).ravel()

    return {
        "threshold": threshold,
        "accuracy": accuracy_score(y_true, predictions),
        "precision": precision_score(
            y_true, predictions, zero_division=0
        ),
        "recall": recall_score(
            y_true, predictions, zero_division=0
        ),
        "f1": f1_score(y_true, predictions, zero_division=0),
        "fpr": fp / (fp + tn) if tn + fp else np.nan,
        "roc_auc": roc_auc_score(y_true, probabilities),
        "pr_auc": average_precision_score(y_true, probabilities),
        "tn": tn,
        "fp": fp,
        "fn": fn,
        "tp": tp,
    }


def evaluate_direction(source_name, target_name):
    print("\n" + "=" * 80)
    print(f"REPEATED THRESHOLD TRANSFER: {source_name} -> {target_name}")
    print("=" * 80)

    X_source, _, y_source = load_tcp_scenario(FILES[source_name])
    X_target, _, y_target = load_tcp_scenario(FILES[target_name])

    target_hashes = set(
        pd.util.hash_pandas_object(X_target, index=False).to_numpy()
    )
    source_hashes = pd.util.hash_pandas_object(X_source, index=False)

    overlap_mask = source_hashes.isin(target_hashes).to_numpy()
    keep = ~overlap_mask

    X_source = X_source.iloc[keep].reset_index(drop=True)
    y_source = y_source[keep]

    print(f"Exact source-target overlaps removed: {overlap_mask.sum():,}")

    groups = pd.util.hash_pandas_object(
        X_source, index=False
    ).to_numpy()

    rows = []

    for seed in SEEDS:
        print(f"\n--- Seed {seed} ---")

        splitter = GroupShuffleSplit(
            n_splits=1,
            test_size=VALIDATION_SIZE,
            random_state=seed,
        )

        train_idx, val_idx = next(
            splitter.split(X_source, y_source, groups=groups)
        )

        X_train = X_source.iloc[train_idx]
        X_val = X_source.iloc[val_idx]

        y_train = y_source[train_idx]
        y_val = y_source[val_idx]

        if len(np.unique(y_train)) < 2 or len(np.unique(y_val)) < 2:
            raise ValueError(f"Seed {seed}: split contains only one class.")

        imputer = SimpleImputer(
            strategy="median",
            keep_empty_features=True,
        )

        X_train_imp = imputer.fit_transform(X_train)
        X_val_imp = imputer.transform(X_val)
        X_target_imp = imputer.transform(X_target)

        model = build_models()["XGBoost"]
        model.fit(X_train_imp, y_train)

        val_probabilities = model.predict_proba(X_val_imp)[:, 1]
        target_probabilities = model.predict_proba(X_target_imp)[:, 1]

        thresholds = {"Default_0.50": 0.50}

        for target_fpr in TARGET_FPRS:
            thresholds[f"Calibrated_FPR_{int(target_fpr * 100)}"] = (
                choose_threshold_for_fpr(
                    y_val, val_probabilities, target_fpr
                )
            )

        for mode, threshold in thresholds.items():
            val_metrics = calculate_metrics(
                y_val, val_probabilities, threshold
            )
            target_metrics = calculate_metrics(
                y_target, target_probabilities, threshold
            )

            row = {
                "source": source_name,
                "target": target_name,
                "seed": seed,
                "mode": mode,
                "validation_fpr": val_metrics["fpr"],
                "validation_recall": val_metrics["recall"],
                **{
                    f"target_{key}": value
                    for key, value in target_metrics.items()
                },
            }

            rows.append(row)

            print(
                f"{mode:20s} | "
                f"threshold={threshold:.5f} | "
                f"val FPR={val_metrics['fpr']:.4f} | "
                f"target FPR={target_metrics['fpr']:.4f} | "
                f"target Recall={target_metrics['recall']:.4f}"
            )

    return rows


def main():
    all_rows = []

    all_rows.extend(evaluate_direction("Infil1", "Infil2"))
    all_rows.extend(evaluate_direction("Infil2", "Infil1"))

    details = pd.DataFrame(all_rows)

    details_path = OUTPUT_DIR / "tcp_threshold_transfer_repeated_details.csv"
    details.to_csv(details_path, index=False)

    metric_columns = [
        "validation_fpr",
        "validation_recall",
        "target_threshold",
        "target_fpr",
        "target_recall",
        "target_precision",
        "target_f1",
        "target_roc_auc",
        "target_pr_auc",
    ]

    summary = (
        details.groupby(["source", "target", "mode"])[metric_columns]
        .agg(["mean", "std"])
        .reset_index()
    )

    summary_path = OUTPUT_DIR / "tcp_threshold_transfer_repeated_summary.csv"
    summary.to_csv(summary_path, index=False)

    print("\n" + "=" * 110)
    print("REPEATED EXPERIMENT: MEAN ± STD")
    print("=" * 110)

    for _, row in summary.iterrows():
        print(
            f"\n{row[('source', '')]} -> {row[('target', '')]} | "
            f"{row[('mode', '')]}"
        )

        for metric in metric_columns:
            mean = row[(metric, "mean")]
            std = row[(metric, "std")]
            print(f"  {metric:22s}: {mean:.4f} ± {std:.4f}")

    print("\nSaved detailed results:", details_path)
    print("Saved summary:", summary_path)


if __name__ == "__main__":
    main()
