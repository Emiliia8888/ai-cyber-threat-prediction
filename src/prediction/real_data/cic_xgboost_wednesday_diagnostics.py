import pandas as pd
import numpy as np
from xgboost import XGBClassifier

from src.prediction.real_data.cic_clean_scenario_split import (
    load_files,
    remove_train_overlap,
    normalize_labels,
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


def main():
    print("Loading training and Wednesday data...")
    train_raw = normalize_labels(load_files(TRAIN_FILES)).drop_duplicates()
    val_raw = normalize_labels(load_files(VALIDATION_FILES)).drop_duplicates()

    # Preserve the original attack labels before binary conversion.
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

    model = XGBClassifier(
        n_estimators=150,
        max_depth=6,
        learning_rate=0.1,
        subsample=0.8,
        colsample_bytree=0.8,
        objective="binary:logistic",
        eval_metric="logloss",
        scale_pos_weight=negatives / positives,
        random_state=42,
        n_jobs=-1,
        tree_method="hist",
    )

    print(f"Training rows: {len(X_train):,}")
    print(f"Wednesday rows: {len(X_val):,}")
    print("Training model...")
    model.fit(X_train_p, y_train)

    probabilities = model.predict_proba(X_val_p)[:, 1]
    results = pd.DataFrame({
        "original_label": original_labels,
        "is_attack": y_val.to_numpy(),
        "attack_probability": probabilities,
    })

    print("\n=== Probability distribution by original label ===")
    summary = results.groupby("original_label")["attack_probability"].agg(
        rows="count",
        mean="mean",
        median="median",
        p90=lambda x: x.quantile(0.90),
        p99=lambda x: x.quantile(0.99),
        maximum="max",
    )
    print(summary.round(6).to_string())

    print("\n=== Detection by label and threshold ===")
    for threshold in [0.001, 0.005, 0.01, 0.02, 0.05, 0.10, 0.20]:
        print(f"\nThreshold: {threshold:.3f}")
        for label, group in results.groupby("original_label"):
            detected = group["attack_probability"] >= threshold
            print(
                f"{label:22s} "
                f"detected={int(detected.sum()):>7,}/{len(group):>7,} "
                f"({detected.mean():.2%})"
            )

    output_path = "reports/cic_xgboost_wednesday_predictions.csv"
    results.to_csv(output_path, index=False, mode="x")
    print(f"\nSaved diagnostic predictions to: {output_path}")
    print("Existing reports and model artifacts are never overwritten.")


if __name__ == "__main__":
    main()
