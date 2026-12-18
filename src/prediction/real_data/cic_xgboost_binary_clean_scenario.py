from pathlib import Path
from time import perf_counter
import json

import numpy as np

from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)
from xgboost import XGBClassifier

from src.prediction.real_data.cic_clean_scenario_split import (
    load_files,
    remove_train_overlap,
    convert_to_binary,
    TRAIN_FILES,
    TEST_FILES,
)
from src.prediction.real_data.cic_preprocessing import (
    clean_invalid_values,
    split_features_and_target,
    build_preprocessor,
)


ROOT_DIR = Path(__file__).resolve().parents[3]
REPORTS_DIR = ROOT_DIR / "reports"


def choose_threshold(y_true, probabilities):
    """
    Choose the threshold that maximizes attack F1 on validation data only.
    In a tie, prefer the higher threshold.
    """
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
            np.isclose(score, best_f1) and threshold > best_threshold
        ):
            best_f1 = float(score)
            best_threshold = float(round(threshold, 2))

    return best_threshold, best_f1


def main():
    print("Loading Monday–Thursday training data and Friday test data...")

    train_df = load_files(TRAIN_FILES)
    test_df = load_files(TEST_FILES)

    train_df = train_df.drop_duplicates().copy()
    test_df = test_df.drop_duplicates().copy()

    print(f"Train rows before overlap removal: {len(train_df)}")
    print(f"Test rows before overlap removal: {len(test_df)}")

    test_df = remove_train_overlap(train=train_df, test=test_df)

    print(f"Train rows: {len(train_df)}")
    print(f"Test rows after overlap removal: {len(test_df)}")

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

    # Split Monday–Thursday only. Friday remains the final test set.
    X_fit, X_val, y_fit, y_val = train_test_split(
        X_train_full,
        y_train_full,
        test_size=0.20,
        random_state=42,
        stratify=y_train_full,
    )

    print("\nTraining distribution:")
    print(y_fit.value_counts().sort_index())

    print("\nValidation distribution:")
    print(y_val.value_counts().sort_index())

    print("\nFriday test distribution:")
    print(y_test.value_counts().sort_index())

    # Compensate for the imbalance between normal and attack samples.
    negatives = int((y_fit == 0).sum())
    positives = int((y_fit == 1).sum())

    if positives == 0:
        raise ValueError("No attack samples found in training data.")

    scale_pos_weight = negatives / positives

    print(f"\nscale_pos_weight: {scale_pos_weight:.4f}")

    # Fit preprocessing only on the training portion.
    print("\nFitting preprocessing on training data only...")

    preprocessor = build_preprocessor(X_fit, scale_numeric=False)

    X_fit_processed = preprocessor.fit_transform(X_fit)
    X_val_processed = preprocessor.transform(X_val)
    X_test_processed = preprocessor.transform(X_test)

    print(f"Processed training shape: {X_fit_processed.shape}")
    print(f"Processed validation shape: {X_val_processed.shape}")
    print(f"Processed Friday test shape: {X_test_processed.shape}")

    print("\nTraining weighted binary XGBoost...")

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

    start_time = perf_counter()
    model.fit(X_fit_processed, y_fit)
    training_seconds = perf_counter() - start_time

    print(f"Training completed in {training_seconds:.2f} seconds.")

    # Select the threshold using validation data, never Friday test data.
    val_probabilities = model.predict_proba(X_val_processed)[:, 1]
    threshold, validation_attack_f1 = choose_threshold(
        y_val,
        val_probabilities,
    )

    print(f"\nSelected threshold: {threshold:.2f}")
    print(f"Validation attack F1: {validation_attack_f1:.4f}")

    # Final evaluation on Friday, using the threshold already selected.
    test_probabilities = model.predict_proba(X_test_processed)[:, 1]
    predictions = (test_probabilities >= threshold).astype(int)

    metrics = {
        "experiment": "weighted_binary_xgboost_clean_scenario",
        "train_rows": int(len(y_fit)),
        "validation_rows": int(len(y_val)),
        "test_rows": int(len(y_test)),
        "scale_pos_weight": float(scale_pos_weight),
        "training_seconds": round(training_seconds, 2),
        "threshold": float(threshold),
        "validation_attack_f1": float(validation_attack_f1),
        "accuracy": float(accuracy_score(y_test, predictions)),
        "macro_f1": float(
            f1_score(y_test, predictions, average="macro")
        ),
        "weighted_f1": float(
            f1_score(y_test, predictions, average="weighted")
        ),
        "attack_precision": float(
            precision_score(y_test, predictions, zero_division=0)
        ),
        "attack_recall": float(
            recall_score(y_test, predictions, zero_division=0)
        ),
        "attack_f1": float(
            f1_score(
                y_test,
                predictions,
                pos_label=1,
                zero_division=0,
            )
        ),
    }

    print("\n=== WEIGHTED XGBOOST: CLEAN SCENARIO RESULTS ===")
    for name, value in metrics.items():
        print(f"{name}: {value}")

    print(
        "\nConfusion matrix "
        "(rows=true, columns=predicted; 0=normal, 1=attack):"
    )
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
    report_path = (
        REPORTS_DIR
        / "cic_xgboost_binary_weighted_scenario_metrics.json"
    )
    report_path.write_text(
        json.dumps(metrics, indent=2),
        encoding="utf-8",
    )

    print(f"\nMetrics saved to: {report_path}")
    print("\nThe existing saved model artifacts were not modified.")


if __name__ == "__main__":
    main()
