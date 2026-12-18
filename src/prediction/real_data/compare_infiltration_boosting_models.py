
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
)
from sklearn.model_selection import GroupShuffleSplit

from xgboost import XGBClassifier
from catboost import CatBoostClassifier
from lightgbm import LGBMClassifier


DATA_DIR = Path.home() / "Desktop" / "CSE-CIC-IDS2018"
OUTPUT_DIR = Path("reports/behavior_relabeling_v2")
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

FILES = {
    "Infil1": DATA_DIR / "Infil1-Wednesday-28-02-2018_TrafficForML_CICFlowMeter.parquet",
    "Infil2": DATA_DIR / "Infil2-Thursday-01-03-2018_TrafficForML_CICFlowMeter.parquet",
}

SAMPLE_PER_CLASS = 20_000
N_SPLITS = 5
RANDOM_STATE = 42

EXCLUDED_COLUMNS = {
    "Protocol", "Label", "target", "scenario", "role",
    "timestamp", "Timestamp", "Flow ID",
}


def load_scenario(path):
    df = pd.read_parquet(path)

    labels = df["Label"].astype(str).str.strip().str.lower()

    udp_mask = df["Protocol"].eq(17)
    df = df.loc[udp_mask].copy()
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


def build_models():
    return {
        "XGBoost": XGBClassifier(
            n_estimators=250,
            max_depth=5,
            learning_rate=0.05,
            subsample=0.8,
            colsample_bytree=0.8,
            min_child_weight=3,
            objective="binary:logistic",
            eval_metric="logloss",
            random_state=RANDOM_STATE,
            n_jobs=4,
            tree_method="hist",
        ),

        "CatBoost": CatBoostClassifier(
            iterations=500,
            depth=6,
            learning_rate=0.05,
            loss_function="Logloss",
            eval_metric="AUC",
            random_seed=RANDOM_STATE,
            verbose=False,
            allow_writing_files=False,
            thread_count=4,
            l2_leaf_reg=5,
        ),

        "LightGBM": LGBMClassifier(
            n_estimators=500,
            max_depth=6,
            num_leaves=31,
            learning_rate=0.05,
            subsample=0.8,
            colsample_bytree=0.8,
            reg_lambda=1.0,
            objective="binary",
            random_state=RANDOM_STATE,
            n_jobs=4,
            verbosity=-1,
            force_col_wise=True,
        ),
    }


def calculate_metrics(y_true, probabilities):
    predictions = (probabilities >= 0.5).astype(int)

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
        "roc_auc": roc_auc_score(y_true, probabilities),
        "pr_auc": average_precision_score(y_true, probabilities),
        "tn": tn,
        "fp": fp,
        "fn": fn,
        "tp": tp,
    }


def main():
    all_results = []

    for scenario, path in FILES.items():
        print(f"\n{'=' * 70}")
        print(f"SCENARIO: {scenario}")
        print(f"{'=' * 70}")

        X, y, groups = load_scenario(path)

        print(f"Rows: {len(X):,}")
        print(f"Features: {X.shape[1]}")
        print(
            f"Benign: {(y == 0).sum():,} | "
            f"Infiltration: {(y == 1).sum():,}"
        )

        splitter = GroupShuffleSplit(
            n_splits=N_SPLITS,
            test_size=0.20,
            random_state=RANDOM_STATE,
        )

        for split_number, (train_idx, val_idx) in enumerate(
            splitter.split(X, y, groups),
            start=1,
        ):
            X_train = X.iloc[train_idx]
            X_val = X.iloc[val_idx]

            y_train = y[train_idx]
            y_val = y[val_idx]

            imputer = SimpleImputer(
                strategy="median",
                keep_empty_features=True,
            )

            X_train_imp = imputer.fit_transform(X_train)
            X_val_imp = imputer.transform(X_val)

            print(
                f"\nSplit {split_number}/{N_SPLITS}: "
                f"train={len(train_idx):,}, "
                f"validation={len(val_idx):,}"
            )

            for model_name, model in build_models().items():
                print(f"  Training {model_name}...", flush=True)

                model.fit(X_train_imp, y_train)

                probabilities = model.predict_proba(
                    X_val_imp
                )[:, 1]

                metrics = calculate_metrics(
                    y_val, probabilities
                )

                row = {
                    "scenario": scenario,
                    "split": split_number,
                    "model": model_name,
                    **metrics,
                }

                all_results.append(row)

                print(
                    f"    AUC={metrics['roc_auc']:.4f} | "
                    f"AP={metrics['pr_auc']:.4f} | "
                    f"F1={metrics['f1']:.4f} | "
                    f"Recall={metrics['recall']:.4f} | "
                    f"FPR={metrics['fpr']:.4f}"
                )

    details = pd.DataFrame(all_results)

    details_path = (
        OUTPUT_DIR / "infiltration_boosting_comparison_details.csv"
    )
    details.to_csv(details_path, index=False)

    metric_columns = [
        "accuracy", "f1", "precision", "recall",
        "fpr", "roc_auc", "pr_auc",
    ]

    summary = (
        details.groupby(["scenario", "model"])[metric_columns]
        .agg(["mean", "std"])
        .reset_index()
    )

    summary_path = (
        OUTPUT_DIR / "infiltration_boosting_comparison_summary.csv"
    )
    summary.to_csv(summary_path, index=False)

    print("\n" + "=" * 70)
    print("FINAL MODEL COMPARISON")
    print("=" * 70)

    for scenario in FILES:
        print(f"\n{scenario}:")

        scenario_data = details[
            details["scenario"] == scenario
        ]

        result = (
            scenario_data.groupby("model")[metric_columns]
            .mean()
            .sort_values("roc_auc", ascending=False)
        )

        print(result.round(4).to_string())

    print("\nSaved:")
    print(details_path)
    print(summary_path)


if __name__ == "__main__":
    main()
