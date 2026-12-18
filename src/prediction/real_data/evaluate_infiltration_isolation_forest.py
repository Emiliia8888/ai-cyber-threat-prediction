
from pathlib import Path

import numpy as np
import pandas as pd

from sklearn.ensemble import IsolationForest
from sklearn.impute import SimpleImputer
from sklearn.metrics import (
    roc_auc_score,
    average_precision_score,
    confusion_matrix,
    precision_score,
    recall_score,
    f1_score,
    accuracy_score,
)
from sklearn.model_selection import GroupShuffleSplit


DATA_DIR = Path.home() / "Desktop" / "CSE-CIC-IDS2018"
OUTPUT_DIR = Path("reports/behavior_relabeling_v2")
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

FILES = {
    "Infil1": DATA_DIR / "Infil1-Wednesday-28-02-2018_TrafficForML_CICFlowMeter.parquet",
    "Infil2": DATA_DIR / "Infil2-Thursday-01-03-2018_TrafficForML_CICFlowMeter.parquet",
}

SAMPLE_PER_CLASS = 20_000
RANDOM_STATE = 42

EXCLUDED_COLUMNS = {
    "Protocol", "Label", "target", "scenario", "role",
    "timestamp", "Timestamp", "Flow ID",
}


def load_scenario(path):
    df = pd.read_parquet(path)

    labels = df["Label"].astype(str).str.strip().str.lower()

    mask = df["Protocol"].eq(17)
    df = df.loc[mask].copy()
    labels = labels.loc[df.index]

    df["target"] = labels.map({
        "benign": 0,
        "infilteration": 1,
        "infiltration": 1,
    })

    df = df.loc[df["target"].notna()].copy()
    df["target"] = df["target"].astype(int)

    numeric_columns = [
        col for col in df.select_dtypes(include=np.number).columns
        if col not in EXCLUDED_COLUMNS
    ]

    sampled = pd.concat(
        [
            group.sample(
                n=min(len(group), SAMPLE_PER_CLASS),
                random_state=RANDOM_STATE,
            )
            for _, group in df.groupby("target")
        ],
        ignore_index=True,
    )

    X = sampled[numeric_columns].replace(
        [np.inf, -np.inf], np.nan
    )

    y = sampled["target"].to_numpy()

    groups = pd.util.hash_pandas_object(
        X, index=False
    ).to_numpy()

    return X, y, groups


def calculate_metrics(y_true, scores, threshold):
    predictions = (scores >= threshold).astype(int)

    tn, fp, fn, tp = confusion_matrix(
        y_true, predictions, labels=[0, 1]
    ).ravel()

    return {
        "accuracy": accuracy_score(y_true, predictions),
        "precision": precision_score(
            y_true, predictions, zero_division=0
        ),
        "recall": recall_score(
            y_true, predictions, zero_division=0
        ),
        "f1": f1_score(
            y_true, predictions, zero_division=0
        ),
        "fpr": fp / (fp + tn) if tn + fp else np.nan,
        "roc_auc": roc_auc_score(y_true, scores),
        "pr_auc": average_precision_score(y_true, scores),
        "tn": tn,
        "fp": fp,
        "fn": fn,
        "tp": tp,
    }


def evaluate_direction(source_name, target_name):
    print(f"\n{'=' * 70}")
    print(f"ISOLATION FOREST: {source_name} -> {target_name}")
    print(f"{'=' * 70}")

    X_source, y_source, groups_source = load_scenario(
        FILES[source_name]
    )

    X_target, y_target, _ = load_scenario(
        FILES[target_name]
    )

    # Remove exact source rows also present in the target scenario.
    target_hashes = set(
        pd.util.hash_pandas_object(
            X_target, index=False
        ).to_numpy()
    )

    source_hashes = pd.util.hash_pandas_object(
        X_source, index=False
    )

    keep = ~source_hashes.isin(target_hashes).to_numpy()

    X_source = X_source.iloc[keep].reset_index(drop=True)
    y_source = y_source[keep]
    groups_source = groups_source[keep]

    # Train and calibrate using benign source records only.
    benign_mask = y_source == 0

    X_benign = X_source.loc[benign_mask].reset_index(drop=True)
    benign_groups = groups_source[benign_mask]

    print(f"Source benign rows: {len(X_benign):,}")
    print(f"Target rows: {len(X_target):,}")

    splitter = GroupShuffleSplit(
        n_splits=1,
        test_size=0.20,
        random_state=RANDOM_STATE,
    )

    train_idx, calibration_idx = next(
        splitter.split(X_benign, groups=benign_groups)
    )

    X_train = X_benign.iloc[train_idx]
    X_calibration = X_benign.iloc[calibration_idx]

    imputer = SimpleImputer(
        strategy="median",
        keep_empty_features=True,
    )

    X_train_imp = imputer.fit_transform(X_train)
    X_calibration_imp = imputer.transform(X_calibration)
    X_target_imp = imputer.transform(X_target)

    model = IsolationForest(
        n_estimators=300,
        max_samples="auto",
        contamination="auto",
        random_state=RANDOM_STATE,
        n_jobs=-1,
    )

    print("Training Isolation Forest on benign traffic only...")
    model.fit(X_train_imp)

    # Higher scores mean more anomalous.
    calibration_scores = -model.decision_function(
        X_calibration_imp
    )

    target_scores = -model.decision_function(
        X_target_imp
    )

    # Thresholds calibrated exclusively on held-out source benign data.
    thresholds = {
        "FPR_5_target": np.quantile(calibration_scores, 0.95),
        "FPR_1_target": np.quantile(calibration_scores, 0.99),
    }

    results = []

    print("\nCalibration:")
    for name, threshold in thresholds.items():
        print(f"{name}: threshold={threshold:.6f}")

        metrics = calculate_metrics(
            y_target,
            target_scores,
            threshold,
        )

        print(
            f"  Target FPR={metrics['fpr']:.4f} | "
            f"Recall={metrics['recall']:.4f} | "
            f"F1={metrics['f1']:.4f} | "
            f"ROC-AUC={metrics['roc_auc']:.4f} | "
            f"PR-AUC={metrics['pr_auc']:.4f}"
        )

        results.append({
            "source": source_name,
            "target": target_name,
            "threshold_policy": name,
            "threshold": threshold,
            **metrics,
        })

    return results


def main():
    results = []

    results.extend(
        evaluate_direction("Infil1", "Infil2")
    )

    results.extend(
        evaluate_direction("Infil2", "Infil1")
    )

    details = pd.DataFrame(results)

    output_path = (
        OUTPUT_DIR / "infiltration_isolation_forest_transfer.csv"
    )

    details.to_csv(output_path, index=False)

    print("\n" + "=" * 70)
    print("FINAL ISOLATION FOREST RESULTS")
    print("=" * 70)

    columns = [
        "source", "target", "threshold_policy",
        "accuracy", "precision", "recall",
        "f1", "fpr", "roc_auc", "pr_auc",
    ]

    print(details[columns].round(4).to_string(index=False))
    print("\nSaved:", output_path)


if __name__ == "__main__":
    main()
