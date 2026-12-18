from pathlib import Path
from time import perf_counter
import json

import numpy as np
import pandas as pd

from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from xgboost import XGBClassifier

from src.prediction.real_data.cic_clean_scenario_split import (
    load_files,
    remove_train_overlap,
    convert_to_binary,
)
from src.prediction.real_data.cic_preprocessing import (
    clean_invalid_values,
    split_features_and_target,
    build_preprocessor,
)

ROOT_DIR = Path(__file__).resolve().parents[3]
REPORTS_DIR = ROOT_DIR / "reports"

TRAIN_FILES = [
    "Benign-Monday-no-metadata.parquet",
    "Bruteforce-Tuesday-no-metadata.parquet",
    "DoS-Wednesday-no-metadata.parquet",
]

TEST_FILES = [
    "Infiltration-Thursday-no-metadata.parquet",
    "WebAttacks-Thursday-no-metadata.parquet",
]


def choose_threshold(y_true, probabilities):
    """Choose attack F1 threshold using validation data only."""
    best_threshold = 0.5
    best_f1 = -1.0

    for threshold in np.arange(0.05, 0.951, 0.01):
        predictions = (probabilities >= threshold).astype(int)
        score = f1_score(
            y_true,
            predictions,
            pos_label=1,
            zero_division=0,
        )

        if score > best_f1 or (
            np.isclose(score, best_f1)
            and threshold > best_threshold
        ):
            best_f1 = float(score)
            best_threshold = float(round(threshold, 2))

    return best_threshold, best_f1


def main():
    print("Loading Monday-Wednesday training data...")
    train_df = load_files(TRAIN_FILES)

    print("\nLoading Thursday holdout data...")
    test_df = load_files(TEST_FILES)

    train_df = train_df.drop_duplicates().copy()
    test_df = test_df.drop_duplicates().copy()

    print(f"\nTraining rows before overlap removal: {len(train_df)}")
    print(f"Thursday rows before overlap removal: {len(test_df)}")

    # Remove Thursday rows with feature vectors already present in training.
    test_df = remove_train_overlap(train=train_df, test=test_df)

    if test_df.empty:
        raise ValueError("Thursday test set is empty after overlap removal.")

    train_df = convert_to_binary(train_df)
    test_df = convert_to_binary(test_df)

    train_df = clean_invalid_values(train_df)
    test_df = clean_invalid_values(test_df)

    X_train_full, y_train_full = split_features_and_target(train_df)
    X_test, y_test = split_features_and_target(test_df)

    if set(X_train_full.columns) != set(X_test.columns):
        missing = sorted(set(X_train_full.columns) - set(X_test.columns))
        extra = sorted(set(X_test.columns) - set(X_train_full.columns))
        raise ValueError(
            f"Feature mismatch. Missing: {missing}; unexpected: {extra}"
        )

    X_test = X_test[X_train_full.columns]

    # Validation is drawn only from Monday-Wednesday.
    X_fit, X_val, y_fit, y_val = train_test_split(
        X_train_full,
        y_train_full,
        test_size=0.20,
        random_state=42,
        stratify=y_train_full,
    )

    print("\nTraining distribution (0=normal, 1=attack):")
    print(y_fit.value_counts().sort_index())

    print("\nValidation distribution:")
    print(y_val.value_counts().sort_index())

    print("\nThursday test distribution:")
    print(y_test.value_counts().sort_index())

    positives = int((y_fit == 1).sum())
    negatives = int((y_fit == 0).sum())

    if positives == 0 or negatives == 0:
        raise ValueError("Training split must contain both classes.")

    scale_pos_weight = negatives / positives
    print(f"\nscale_pos_weight: {scale_pos_weight:.4f}")

    print("\nFitting preprocessing on training split only...")
    preprocessor = build_preprocessor(X_fit, scale_numeric=False)

    X_fit_processed = preprocessor.fit_transform(X_fit)
    X_val_processed = preprocessor.transform(X_val)
    X_test_processed = preprocessor.transform(X_test)

    print(f"Processed training shape: {X_fit_processed.shape}")
    print(f"Processed validation shape: {X_val_processed.shape}")
    print(f"Processed Thursday shape: {X_test_processed.shape}")

    model = XGBClassifier(
        n_estimators=150,
        max_depth=6,
        learning_rate=0.1,
        subsample=0.8,
        colsample_bytree=0.8,
        objective="binary:logistic",
        eval_metric="logloss",
        scale_pos_weight=scale_pos_weight,
        random_state=42,
        n_jobs=-1,
        tree_method="hist",
    )

    print("\nTraining binary XGBoost...")
    start = perf_counter()
    model.fit(X_fit_processed, y_fit)
    training_seconds = perf_counter() - start
    print(f"Training completed in {training_seconds:.2f} seconds.")

    # Threshold is selected only on the validation subset.
    val_probabilities = model.predict_proba(X_val_processed)[:, 1]
    threshold, validation_f1 = choose_threshold(y_val, val_probabilities)

    # Thursday is used only for final evaluation.
    test_probabilities = model.predict_proba(X_test_processed)[:, 1]
    predictions = (test_probabilities >= threshold).astype(int)

    metrics = {
        "experiment": "binary_xgboost_monday_wednesday_train_thursday_holdout",
        "train_days": ["Monday", "Tuesday", "Wednesday"],
        "test_days": ["Thursday"],
        "train_rows": int(len(y_fit)),
        "validation_rows": int(len(y_val)),
        "test_rows": int(len(y_test)),
        "train_normal_rows": int((y_fit == 0).sum()),
        "train_attack_rows": int((y_fit == 1).sum()),
        "test_normal_rows": int((y_test == 0).sum()),
        "test_attack_rows": int((y_test == 1).sum()),
        "scale_pos_weight": float(scale_pos_weight),
        "training_seconds": round(training_seconds, 2),
        "threshold": float(threshold),
        "validation_attack_f1": float(validation_f1),
        "accuracy": float(accuracy_score(y_test, predictions)),
        "macro_f1": float(
            f1_score(y_test, predictions, average="macro", zero_division=0)
        ),
        "weighted_f1": float(
            f1_score(y_test, predictions, average="weighted", zero_division=0)
        ),
        "attack_precision": float(
            precision_score(y_test, predictions, zero_division=0)
        ),
        "attack_recall": float(
            recall_score(y_test, predictions, zero_division=0)
        ),
        "attack_f1": float(
            f1_score(y_test, predictions, pos_label=1, zero_division=0)
        ),
        "confusion_matrix": confusion_matrix(
            y_test, predictions, labels=[0, 1]
        ).tolist(),
    }

    if y_test.nunique() == 2:
        metrics["roc_auc"] = float(
            roc_auc_score(y_test, test_probabilities)
        )
    else:
        metrics["roc_auc"] = None

    print("\n=== THURSDAY HOLDOUT RESULTS ===")
    for name, value in metrics.items():
        print(f"{name}: {value}")

    print("\nConfusion matrix (rows=true, columns=predicted):")
    print(confusion_matrix(y_test, predictions, labels=[0, 1]))

    print("\nClassification report:")
    print(
        classification_report(
            y_test,
            predictions,
            labels=[0, 1],
            target_names=["normal", "attack"],
            digits=4,
            zero_division=0,
        )
    )

    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    report_path = REPORTS_DIR / "cic_xgboost_thursday_holdout_metrics.json"
    with report_path.open("x", encoding="utf-8") as report_file:
        json.dump(metrics, report_file, indent=2)
    print(f"\nReport saved to: {report_path}")
    print("Existing model artifacts and reports were not overwritten.")


if __name__ == "__main__":
    main()
