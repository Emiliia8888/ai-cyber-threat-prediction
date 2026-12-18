from pathlib import Path
import hashlib
import warnings

import numpy as np
import pandas as pd

from sklearn.base import clone
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import GroupShuffleSplit
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    roc_auc_score,
    average_precision_score,
    precision_score,
    recall_score,
    confusion_matrix,
)

warnings.filterwarnings("ignore", category=RuntimeWarning)

SEED = 42
SAMPLE_PER_CLASS = 20_000
N_SPLITS = 5

DATA_DIR = Path.home() / "Desktop" / "CSE-CIC-IDS2018"
OUT_DIR = Path("reports/behavior_relabeling_v2")
OUT_DIR.mkdir(parents=True, exist_ok=True)

FILES = {
    "Infil1": DATA_DIR / "Infil1-Wednesday-28-02-2018_TrafficForML_CICFlowMeter.parquet",
    "Infil2": DATA_DIR / "Infil2-Thursday-01-03-2018_TrafficForML_CICFlowMeter.parquet",
}

def normalize_label(value):
    return str(value).strip().lower()

def load_scenario(name, path):
    print(f"\nLoading {name}: {path}")
    df = pd.read_parquet(path)

    if "Protocol" not in df.columns or "Label" not in df.columns:
        raise ValueError(f"{name}: missing Protocol or Label column")

    df = df[df["Protocol"] == 17].copy()
    labels = df["Label"].map(normalize_label)

    benign = df[labels == "benign"].copy()
    attack = df[labels.isin(["infilteration", "infiltration"])].copy()

    if len(benign) < SAMPLE_PER_CLASS or len(attack) < SAMPLE_PER_CLASS:
        raise ValueError(
            f"{name}: insufficient rows: "
            f"Benign={len(benign)}, Infiltration={len(attack)}"
        )

    benign = benign.sample(n=SAMPLE_PER_CLASS, random_state=SEED)
    attack = attack.sample(n=SAMPLE_PER_CLASS, random_state=SEED)

    sampled = pd.concat([benign, attack], ignore_index=True)
    y = np.r_[
        np.zeros(len(benign), dtype=int),
        np.ones(len(attack), dtype=int),
    ]

    excluded = {
        "Protocol", "Label", "target", "scenario", "role",
        "timestamp", "Timestamp", "Flow ID",
    }

    numeric_columns = [
        col for col in sampled.select_dtypes(include=[np.number]).columns
        if col not in excluded
    ]

    X = sampled[numeric_columns].replace([np.inf, -np.inf], np.nan)

    print(
        f"{name}: sampled={len(sampled)}, features={X.shape[1]}, "
        f"Benign={int((y == 0).sum())}, Infiltration={int((y == 1).sum())}"
    )

    return X.reset_index(drop=True), pd.Series(y, name="target")

def make_groups(X):
    # Exact feature-row grouping; no rounding or approximate matching.
    hashes = pd.util.hash_pandas_object(X, index=False)
    return hashes.to_numpy()

def make_models():
    return {
        "LogisticRegression": Pipeline([
            ("imputer", SimpleImputer(
                strategy="median",
                keep_empty_features=True,
            )),
            ("scaler", StandardScaler()),
            ("model", LogisticRegression(
                class_weight="balanced",
                max_iter=3000,
                random_state=SEED,
            )),
        ]),
        "RandomForest": Pipeline([
            ("imputer", SimpleImputer(
                strategy="median",
                keep_empty_features=True,
            )),
            ("model", RandomForestClassifier(
                n_estimators=150,
                max_features="sqrt",
                min_samples_leaf=2,
                class_weight="balanced_subsample",
                random_state=SEED,
                n_jobs=-1,
            )),
        ]),
    }

def calculate_metrics(y_true, y_pred, scores):
    tn, fp, fn, tp = confusion_matrix(
        y_true, y_pred, labels=[0, 1]
    ).ravel()

    return {
        "accuracy": accuracy_score(y_true, y_pred),
        "f1": f1_score(y_true, y_pred, zero_division=0),
        "roc_auc": roc_auc_score(y_true, scores),
        "average_precision": average_precision_score(y_true, scores),
        "precision": precision_score(y_true, y_pred, zero_division=0),
        "recall": recall_score(y_true, y_pred, zero_division=0),
        "fpr": fp / (fp + tn) if (fp + tn) else np.nan,
        "TN": int(tn),
        "FP": int(fp),
        "FN": int(fn),
        "TP": int(tp),
    }

def evaluate_within(name, X, y, results):
    print(f"\n--- WITHIN-SCENARIO: {name} ---")
    groups = make_groups(X)
    splitter = GroupShuffleSplit(
        n_splits=N_SPLITS,
        test_size=0.25,
        random_state=SEED,
    )

    models = make_models()

    for split_no, (train_idx, test_idx) in enumerate(
        splitter.split(X, y, groups), start=1
    ):
        X_train, X_test = X.iloc[train_idx], X.iloc[test_idx]
        y_train, y_test = y.iloc[train_idx], y.iloc[test_idx]

        print(
            f"Split {split_no}: train={len(train_idx)}, "
            f"test={len(test_idx)}"
        )

        for model_name, prototype in models.items():
            model = clone(prototype)
            model.fit(X_train, y_train)

            predictions = model.predict(X_test)
            scores = model.predict_proba(X_test)[:, 1]

            row = {
                "evaluation": "within",
                "scenario": name,
                "train_scenario": name,
                "test_scenario": name,
                "model": model_name,
                "split": split_no,
                "train_rows": len(train_idx),
                "test_rows": len(test_idx),
            }
            row.update(calculate_metrics(y_test, predictions, scores))
            results.append(row)

            print(
                f"  {model_name}: "
                f"AUC={row['roc_auc']:.4f}, "
                f"F1={row['f1']:.4f}, "
                f"FPR={row['fpr']:.4f}"
            )

def evaluate_cross(train_name, test_name, datasets, results):
    print(f"\n--- CROSS-SCENARIO: {train_name} -> {test_name} ---")

    X_train, y_train = datasets[train_name]
    X_test, y_test = datasets[test_name]

    # Ensure identical feature order in both scenarios.
    common = [c for c in X_train.columns if c in X_test.columns]
    X_train = X_train[common].copy()
    X_test = X_test[common].copy()

    # Remove training rows whose exact feature vectors occur in test.
    train_groups = make_groups(X_train)
    test_groups = set(make_groups(X_test))
    keep = ~np.isin(train_groups, list(test_groups))

    X_train = X_train.loc[keep].reset_index(drop=True)
    y_train = y_train.loc[keep].reset_index(drop=True)

    print(
        f"Features={len(common)}, train after overlap removal={len(X_train)}, "
        f"test={len(X_test)}, removed={int((~keep).sum())}"
    )

    for model_name, prototype in make_models().items():
        model = clone(prototype)
        model.fit(X_train, y_train)

        predictions = model.predict(X_test)
        scores = model.predict_proba(X_test)[:, 1]

        row = {
            "evaluation": "cross",
            "scenario": f"{train_name}_to_{test_name}",
            "train_scenario": train_name,
            "test_scenario": test_name,
            "model": model_name,
            "split": 1,
            "train_rows": len(X_train),
            "test_rows": len(X_test),
        }
        row.update(calculate_metrics(y_test, predictions, scores))
        results.append(row)

        print(
            f"  {model_name}: "
            f"AUC={row['roc_auc']:.4f}, "
            f"F1={row['f1']:.4f}, "
            f"FPR={row['fpr']:.4f}"
        )

def main():
    datasets = {
        name: load_scenario(name, path)
        for name, path in FILES.items()
    }

    # Use the same feature set for both scenarios.
    common = [
        col for col in datasets["Infil1"][0].columns
        if col in datasets["Infil2"][0].columns
    ]

    for name in datasets:
        X, y = datasets[name]
        datasets[name] = (X[common].copy(), y)

    print(f"\nCommon numeric features: {len(common)}")

    results = []

    # Within-scenario: five grouped splits per scenario.
    for name, (X, y) in datasets.items():
        evaluate_within(name, X, y, results)

    # Cross-scenario: both transfer directions.
    evaluate_cross("Infil1", "Infil2", datasets, results)
    evaluate_cross("Infil2", "Infil1", datasets, results)

    detail = pd.DataFrame(results)
    detail_path = OUT_DIR / "infiltration_model_comparison_details.csv"
    detail.to_csv(detail_path, index=False)

    metric_columns = [
        "accuracy", "f1", "roc_auc", "average_precision",
        "precision", "recall", "fpr",
    ]

    summary = (
        detail.groupby(
            ["evaluation", "scenario", "model"], as_index=False
        )[metric_columns]
        .agg(["mean", "std"])
    )

    summary.columns = [
        "_".join(str(part) for part in col if part).strip("_")
        if isinstance(col, tuple) else col
        for col in summary.columns
    ]

    summary_path = OUT_DIR / "infiltration_model_comparison_summary.csv"
    summary.to_csv(summary_path, index=False)

    print("\n=== SUMMARY ===")
    print(summary.to_string(index=False))
    print(f"\nSaved details: {detail_path}")
    print(f"Saved summary: {summary_path}")

if __name__ == "__main__":
    main()
