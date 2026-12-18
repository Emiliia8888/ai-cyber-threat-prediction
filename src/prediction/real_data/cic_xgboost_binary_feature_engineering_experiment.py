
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
from src.prediction.real_data.cic_feature_engineering import add_cic_features
from src.prediction.real_data.cic_preprocessing import (
    clean_invalid_values,
    split_features_and_target,
    build_preprocessor,
)

ROOT_DIR = Path(__file__).resolve().parents[3]
REPORTS_DIR = ROOT_DIR / "reports"


def choose_threshold(y_true, probabilities):
    best_threshold = 0.5
    best_f1 = -1.0

    for threshold in np.arange(0.05, 0.951, 0.01):
        predictions = (probabilities >= threshold).astype(int)
        score = f1_score(
            y_true, predictions, pos_label=1, zero_division=0
        )
        if score > best_f1 or (
            np.isclose(score, best_f1) and threshold > best_threshold
        ):
            best_f1 = float(score)
            best_threshold = float(round(threshold, 2))

    return best_threshold, best_f1


def evaluate_variant(name, X_fit, y_fit, X_val, y_val, X_test, y_test):
    print(f"\n{'=' * 18} {name} {'=' * 18}")

    preprocessor = build_preprocessor(X_fit, scale_numeric=False)
    X_fit_processed = preprocessor.fit_transform(X_fit)
    X_val_processed = preprocessor.transform(X_val)
    X_test_processed = preprocessor.transform(X_test)

    negatives = int((y_fit == 0).sum())
    positives = int((y_fit == 1).sum())
    if positives == 0:
        raise ValueError("No attack samples found in training data.")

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

    start = perf_counter()
    model.fit(X_fit_processed, y_fit)
    training_seconds = perf_counter() - start

    val_probabilities = model.predict_proba(X_val_processed)[:, 1]
    threshold, val_f1 = choose_threshold(y_val, val_probabilities)

    test_probabilities = model.predict_proba(X_test_processed)[:, 1]
    predictions = (test_probabilities >= threshold).astype(int)

    result = {
        "experiment": name,
        "raw_feature_count": int(X_fit.shape[1]),
        "processed_feature_count": int(X_fit_processed.shape[1]),
        "training_seconds": round(training_seconds, 2),
        "threshold_selected_on_validation": threshold,
        "validation_attack_f1": float(val_f1),
        "friday_accuracy": float(accuracy_score(y_test, predictions)),
        "friday_macro_f1": float(
            f1_score(y_test, predictions, average="macro", zero_division=0)
        ),
        "friday_weighted_f1": float(
            f1_score(y_test, predictions, average="weighted", zero_division=0)
        ),
        "friday_attack_precision": float(
            precision_score(y_test, predictions, pos_label=1, zero_division=0)
        ),
        "friday_attack_recall": float(
            recall_score(y_test, predictions, pos_label=1, zero_division=0)
        ),
        "friday_attack_f1": float(
            f1_score(y_test, predictions, pos_label=1, zero_division=0)
        ),
        "friday_confusion_matrix": confusion_matrix(
            y_test, predictions, labels=[0, 1]
        ).tolist(),
        "friday_classification_report": classification_report(
            y_test,
            predictions,
            labels=[0, 1],
            target_names=["Benign", "Attack"],
            output_dict=True,
            zero_division=0,
        ),
    }

    print(f"Raw features: {result['raw_feature_count']}")
    print(f"Processed features: {result['processed_feature_count']}")
    print(f"Selected validation threshold: {threshold:.2f}")
    print(f"Validation attack F1: {val_f1:.4f}")
    print(f"Friday Accuracy: {result['friday_accuracy']:.4f}")
    print(f"Friday Macro F1: {result['friday_macro_f1']:.4f}")
    print(f"Friday Attack Precision: {result['friday_attack_precision']:.4f}")
    print(f"Friday Attack Recall: {result['friday_attack_recall']:.4f}")
    print(f"Friday Attack F1: {result['friday_attack_f1']:.4f}")
    print("Friday confusion matrix [[TN, FP], [FN, TP]]:")
    print(result["friday_confusion_matrix"])

    return result


def main():
    print("Loading Monday–Thursday training data and Friday test data...")
    train_df = load_files(TRAIN_FILES).drop_duplicates().copy()
    test_df = load_files(TEST_FILES).drop_duplicates().copy()

    print(f"Train rows before overlap removal: {len(train_df):,}")
    print(f"Friday rows before overlap removal: {len(test_df):,}")

    test_df = remove_train_overlap(train=train_df, test=test_df)

    train_df = clean_invalid_values(convert_to_binary(train_df))
    test_df = clean_invalid_values(convert_to_binary(test_df))

    # Apply the identical row split before constructing either feature set.
    X_full, y_full = split_features_and_target(train_df)
    X_test, y_test = split_features_and_target(test_df)

    if set(X_full.columns) != set(X_test.columns):
        missing = sorted(set(X_full.columns) - set(X_test.columns))
        extra = sorted(set(X_test.columns) - set(X_full.columns))
        raise ValueError(
            f"Feature mismatch. Missing in Friday: {missing}; "
            f"unexpected in Friday: {extra}"
        )

    X_test = X_test[X_full.columns]

    X_fit, X_val, y_fit, y_val = train_test_split(
        X_full,
        y_full,
        test_size=0.20,
        random_state=42,
        stratify=y_full,
    )

    print(f"Fit rows: {len(X_fit):,}")
    print(f"Validation rows: {len(X_val):,}")
    print(f"Friday rows after overlap removal: {len(X_test):,}")

    # Baseline: original features only.
    baseline = evaluate_variant(
        "baseline_raw_features",
        X_fit.copy(),
        y_fit,
        X_val.copy(),
        y_val,
        X_test.copy(),
        y_test,
    )

    # Engineered: add features independently to each split.
    X_fit_fe = add_cic_features(X_fit.copy())
    X_val_fe = add_cic_features(X_val.copy())
    X_test_fe = add_cic_features(X_test.copy())

    # Keep columns aligned in the same order.
    engineered_columns = X_fit_fe.columns.tolist()
    if set(engineered_columns) != set(X_val_fe.columns):
        raise ValueError("Feature mismatch between fit and validation.")
    if set(engineered_columns) != set(X_test_fe.columns):
        raise ValueError("Feature mismatch between fit and Friday test.")

    X_val_fe = X_val_fe[engineered_columns]
    X_test_fe = X_test_fe[engineered_columns]

    engineered = evaluate_variant(
        "with_engineered_features",
        X_fit_fe,
        y_fit,
        X_val_fe,
        y_val,
        X_test_fe,
        y_test,
    )

    report = {
        "description": (
            "Baseline versus CIC engineered features. Same rows, split, "
            "XGBoost parameters and validation-only threshold selection."
        ),
        "train_files": TRAIN_FILES,
        "test_files": TEST_FILES,
        "fit_rows": int(len(y_fit)),
        "validation_rows": int(len(y_val)),
        "friday_rows": int(len(y_test)),
        "fit_class_counts": {
            str(k): int(v) for k, v in y_fit.value_counts().sort_index().items()
        },
        "validation_class_counts": {
            str(k): int(v) for k, v in y_val.value_counts().sort_index().items()
        },
        "friday_class_counts": {
            str(k): int(v) for k, v in y_test.value_counts().sort_index().items()
        },
        "results": [baseline, engineered],
    }

    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    output_path = REPORTS_DIR / "cic_xgboost_binary_feature_engineering_experiment.json"
    with output_path.open("x", encoding="utf-8") as f:
        json.dump(report, f, indent=2, ensure_ascii=False)

    print(f"\nSaved report to: {output_path}")


if __name__ == "__main__":
    main()
