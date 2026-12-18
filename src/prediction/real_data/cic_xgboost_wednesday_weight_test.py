import json
from pathlib import Path

import numpy as np
import pandas as pd
from xgboost import XGBClassifier
from sklearn.metrics import (
    average_precision_score,
    precision_score,
    recall_score,
    f1_score,
)

from src.prediction.real_data.cic_clean_scenario_split import (
    load_files,
    normalize_labels,
    remove_train_overlap,
    convert_to_binary,
)
from src.prediction.real_data.cic_preprocessing import (
    clean_invalid_values,
    split_features_and_target,
    build_preprocessor,
)


TRAIN_FILES = [
    "Benign-Monday-no-metadata.parquet",
    "Bruteforce-Tuesday-no-metadata.parquet",
]
VALIDATION_FILES = ["DoS-Wednesday-no-metadata.parquet"]
THRESHOLDS = [0.001, 0.005, 0.01, 0.02, 0.05, 0.10]


def main():
    print("Loading data...")
    train_raw = normalize_labels(load_files(TRAIN_FILES)).drop_duplicates()
    val_raw = normalize_labels(load_files(VALIDATION_FILES)).drop_duplicates()
    val_raw = remove_train_overlap(train_raw, val_raw)

    original_labels = val_raw["Label"].astype(str).str.strip().reset_index(drop=True)

    train = clean_invalid_values(convert_to_binary(train_raw.copy()))
    val = clean_invalid_values(convert_to_binary(val_raw.copy()))

    X_train, y_train = split_features_and_target(train)
    X_val, y_val = split_features_and_target(val)
    X_val = X_val[X_train.columns]

    preprocessor = build_preprocessor(X_train, scale_numeric=False)
    X_train_p = preprocessor.fit_transform(X_train)
    X_val_p = preprocessor.transform(X_val)

    negatives = int((y_train == 0).sum())
    positives = int((y_train == 1).sum())
    weight = negatives / positives

    print(f"Training rows: {len(y_train):,}")
    print(f"Wednesday rows: {len(y_val):,}")
    print(f"Training positive-class weight: {weight:.3f}")
    print(f"Wednesday attack prevalence: {y_val.mean():.4f}")

    common_params = dict(
        n_estimators=200,
        max_depth=3,
        min_child_weight=10,
        learning_rate=0.05,
        subsample=0.8,
        colsample_bytree=0.8,
        reg_lambda=10.0,
        reg_alpha=0.1,
        gamma=0.1,
        objective="binary:logistic",
        eval_metric="logloss",
        random_state=42,
        n_jobs=-1,
        tree_method="hist",
    )

    results = []
    predictions_by_model = {}

    for name, pos_weight in [
        ("weighted", weight),
        ("unweighted", 1.0),
    ]:
        print(f"\nTraining {name} model...")
        model = XGBClassifier(
            **common_params,
            scale_pos_weight=pos_weight,
        )
        model.fit(X_train_p, y_train)
        probabilities = model.predict_proba(X_val_p)[:, 1]
        predictions_by_model[name] = probabilities

        ap = average_precision_score(y_val, probabilities)
        print(f"Average Precision: {ap:.6f}")

        for threshold in THRESHOLDS:
            predicted = (probabilities >= threshold).astype(int)
            results.append({
                "model": name,
                "threshold": threshold,
                "average_precision": ap,
                "precision": precision_score(
                    y_val, predicted, zero_division=0
                ),
                "recall": recall_score(
                    y_val, predicted, zero_division=0
                ),
                "attack_f1": f1_score(
                    y_val, predicted, zero_division=0
                ),
                "predicted_attack_rate": float(predicted.mean()),
            })

        label_df = pd.DataFrame({
            "original_label": original_labels,
            "probability": probabilities,
        })
        print("\nProbability summary by original label:")
        print(
            label_df.groupby("original_label")["probability"]
            .agg(
                rows="count",
                median="median",
                p90=lambda x: x.quantile(0.90),
                p99=lambda x: x.quantile(0.99),
                maximum="max",
            )
            .round(6)
            .to_string()
        )

    report_dir = Path("reports")
    report_dir.mkdir(exist_ok=True)

    metrics_path = report_dir / "cic_xgboost_wednesday_weight_test.csv"
    pd.DataFrame(results).to_csv(metrics_path, index=False, mode="x")

    predictions_path = report_dir / "cic_xgboost_wednesday_weight_predictions.csv"
    pd.DataFrame({
        "original_label": original_labels,
        "true_binary_label": y_val.to_numpy(),
        "weighted_probability": predictions_by_model["weighted"],
        "unweighted_probability": predictions_by_model["unweighted"],
    }).to_csv(predictions_path, index=False, mode="x")

    print("\n=== METRICS BY THRESHOLD ===")
    print(pd.DataFrame(results).round(5).to_string(index=False))
    print(f"\nSaved metrics: {metrics_path}")
    print(f"Saved predictions: {predictions_path}")
    print("Existing reports and model artifacts are never overwritten.")


if __name__ == "__main__":
    main()
