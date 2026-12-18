
from pathlib import Path

import numpy as np
import pandas as pd

from sklearn.model_selection import GroupShuffleSplit
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
    confusion_matrix,
)

SEED = 42
N_SPLITS = 5
VALIDATION_SIZE = 0.20
SAMPLE_PER_CLASS = 20_000

DATA_DIR = Path.home() / "Desktop" / "CSE-CIC-IDS2018"
REPORT_DIR = Path("reports/behavior_relabeling_v2")
REPORT_DIR.mkdir(parents=True, exist_ok=True)

FILES = {
    "Infil1": DATA_DIR / (
        "Infil1-Wednesday-28-02-2018_TrafficForML_CICFlowMeter.parquet"
    ),
    "Infil2": DATA_DIR / (
        "Infil2-Thursday-01-03-2018_TrafficForML_CICFlowMeter.parquet"
    ),
}


def load_scenario(path):
    df = pd.read_parquet(path)

    df["Label"] = (
        df["Label"].astype(str).str.strip().str.lower()
    )

    df = df[df["Protocol"] == 17].copy()

    benign = df[df["Label"] == "benign"]
    attack = df[
        df["Label"].isin(["infilteration", "infiltration"])
    ]

    if benign.empty or attack.empty:
        raise ValueError(
            f"Missing classes in {path.name}: "
            f"benign={len(benign)}, attack={len(attack)}"
        )

    benign = benign.sample(
        n=min(SAMPLE_PER_CLASS, len(benign)),
        random_state=SEED,
    )
    attack = attack.sample(
        n=min(SAMPLE_PER_CLASS, len(attack)),
        random_state=SEED,
    )

    sampled = pd.concat([benign, attack], ignore_index=True)

    excluded = {
        "Label", "Protocol", "target", "scenario", "role",
        "timestamp", "Timestamp", "Flow ID",
    }

    feature_cols = [
        c for c in sampled.select_dtypes(include=np.number).columns
        if c not in excluded
    ]

    X = sampled[feature_cols].replace([np.inf, -np.inf], np.nan)
    y = (
        sampled["Label"]
        .isin(["infilteration", "infiltration"])
        .astype(int)
    )

    # Exact feature-row groups: identical vectors stay together.
    groups = pd.util.hash_pandas_object(
        X, index=False
    ).to_numpy()

    return X, y, groups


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


def select_threshold(y_true, scores, max_fpr):
    """
    Select the threshold with the highest validation recall
    while keeping validation FPR <= max_fpr.
    """
    fpr, tpr, thresholds = roc_curve(y_true, scores)

    feasible = np.flatnonzero(fpr <= max_fpr)

    if len(feasible) == 0:
        return float("inf")

    best_recall = np.max(tpr[feasible])
    candidates = feasible[tpr[feasible] == best_recall]

    # When recall ties, prefer the threshold with lower FPR.
    best_idx = candidates[np.argmin(fpr[candidates])]

    return float(thresholds[best_idx])


def calculate_metrics(y_true, scores, threshold):
    predictions = (scores >= threshold).astype(int)

    tn, fp, fn, tp = confusion_matrix(
        y_true, predictions, labels=[0, 1]
    ).ravel()

    return {
        "accuracy": accuracy_score(y_true, predictions),
        "f1": f1_score(y_true, predictions, zero_division=0),
        "precision": precision_score(
            y_true, predictions, zero_division=0
        ),
        "recall": recall_score(
            y_true, predictions, zero_division=0
        ),
        "fpr": fp / (fp + tn) if (fp + tn) else np.nan,
        "roc_auc": roc_auc_score(y_true, scores),
        "average_precision": average_precision_score(
            y_true, scores
        ),
        "tn": int(tn),
        "fp": int(fp),
        "fn": int(fn),
        "tp": int(tp),
    }


def run_direction(source_name, target_name, datasets, details):
    X_source, y_source, groups_source = datasets[source_name]
    X_target, y_target, groups_target = datasets[target_name]

    common_features = sorted(
        set(X_source.columns) & set(X_target.columns)
    )

    X_source = X_source[common_features].copy()
    X_target = X_target[common_features].copy()

    # Remove exact source feature rows also present in target.
    target_hashes = set(groups_target.tolist())
    keep = ~pd.Series(groups_source).isin(target_hashes).to_numpy()

    X_source = X_source.loc[keep].reset_index(drop=True)
    y_source = y_source.loc[keep].reset_index(drop=True)
    groups_source = groups_source[keep]

    print(
        f"\n{source_name} -> {target_name}: "
        f"source after overlap removal={len(X_source)}, "
        f"target={len(X_target)}, features={len(common_features)}"
    )

    splitter = GroupShuffleSplit(
        n_splits=N_SPLITS,
        test_size=VALIDATION_SIZE,
        random_state=SEED,
    )

    for split_id, (fit_idx, val_idx) in enumerate(
        splitter.split(X_source, y_source, groups_source),
        start=1,
    ):
        X_fit = X_source.iloc[fit_idx]
        y_fit = y_source.iloc[fit_idx]

        X_val = X_source.iloc[val_idx]
        y_val = y_source.iloc[val_idx]

        print(f"  Split {split_id}/{N_SPLITS}")

        for model_name, model_template in make_models().items():
            model = model_template
            model.fit(X_fit, y_fit)

            val_scores = model.predict_proba(X_val)[:, 1]
            target_scores = model.predict_proba(X_target)[:, 1]

            # Threshold 0.5 is included as the baseline.
            thresholds = {
                "default_0.50": 0.50,
            }

            for cap in (0.05, 0.10):
                thresholds[f"validation_FPR_{int(cap * 100)}pct"] = (
                    select_threshold(y_val, val_scores, cap)
                )

            for threshold_name, threshold in thresholds.items():
                val_metrics = calculate_metrics(
                    y_val, val_scores, threshold
                )
                target_metrics = calculate_metrics(
                    y_target, target_scores, threshold
                )

                details.append({
                    "source": source_name,
                    "target": target_name,
                    "split": split_id,
                    "model": model_name,
                    "threshold_rule": threshold_name,
                    "threshold": threshold,
                    **{
                        f"validation_{k}": v
                        for k, v in val_metrics.items()
                    },
                    **{
                        f"target_{k}": v
                        for k, v in target_metrics.items()
                    },
                })

                print(
                    f"    {model_name:20s} "
                    f"{threshold_name:24s} "
                    f"threshold={threshold:.5f} "
                    f"validation FPR={val_metrics['fpr']:.3f} "
                    f"target FPR={target_metrics['fpr']:.3f} "
                    f"target recall={target_metrics['recall']:.3f} "
                    f"target AUC={target_metrics['roc_auc']:.3f}"
                )


def main():
    print("Loading Infiltration datasets...")

    datasets = {
        name: load_scenario(path)
        for name, path in FILES.items()
    }

    details = []

    run_direction("Infil1", "Infil2", datasets, details)
    run_direction("Infil2", "Infil1", datasets, details)

    details_df = pd.DataFrame(details)

    details_path = (
        REPORT_DIR / "infiltration_cross_thresholds_details.csv"
    )
    details_df.to_csv(details_path, index=False)

    metric_cols = [
        "target_accuracy",
        "target_f1",
        "target_precision",
        "target_recall",
        "target_fpr",
        "target_roc_auc",
        "target_average_precision",
        "validation_fpr",
        "validation_recall",
    ]

    summary = (
        details_df
        .groupby(
            ["source", "target", "model", "threshold_rule"]
        )[metric_cols]
        .agg(["mean", "std"])
        .reset_index()
    )

    summary_path = (
        REPORT_DIR / "infiltration_cross_thresholds_summary.csv"
    )
    summary.to_csv(summary_path, index=False)

    print("\nSaved:")
    print(details_path)
    print(summary_path)

    print("\nSummary:")
    print(summary.to_string(index=False))


if __name__ == "__main__":
    main()
