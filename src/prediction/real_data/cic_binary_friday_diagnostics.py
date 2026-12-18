from time import perf_counter

import numpy as np
import pandas as pd
from xgboost import XGBClassifier
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)

from src.prediction.real_data.cic_clean_scenario_split import (
    TRAIN_FILES,
    TEST_FILES,
    load_files,
    remove_train_overlap,
    convert_to_binary,
)
from src.prediction.real_data.cic_preprocessing import (
    clean_invalid_values,
    split_features_and_target,
    build_preprocessor,
)


THRESHOLD = 0.02

PARAMS = {
    "max_depth": 4,
    "min_child_weight": 10,
    "reg_lambda": 10.0,
    "reg_alpha": 0.1,
    "gamma": 0.1,
}


def print_probability_diagnostics(y_true, probabilities):
    """Print probability-ranking metrics and score distributions."""

    y_array = np.asarray(y_true).reshape(-1)
    attack_mask = y_array == 1
    normal_mask = y_array == 0

    print(
        f"ROC-AUC: "
        f"{roc_auc_score(y_array, probabilities):.4f}"
    )
    print(
        f"Average precision (PR-AUC): "
        f"{average_precision_score(y_array, probabilities):.4f}"
    )

    for name, mask in [
        ("Normal", normal_mask),
        ("Attack", attack_mask),
    ]:
        scores = probabilities[mask]

        if len(scores) == 0:
            print(f"{name}: no samples")
            continue

        percentiles = np.percentile(
            scores, [50, 90, 95, 99]
        )

        print(
            f"{name} probability percentiles "
            f"(50/90/95/99%): {percentiles.round(4)}"
        )


def main():
    print("Loading Monday–Thursday training data...")
    train_raw = load_files(TRAIN_FILES).drop_duplicates()

    print("\nLoading Friday scenarios...")
    friday_frames = {
        filename: load_files([filename]).drop_duplicates()
        for filename in TEST_FILES
    }

    friday_raw = pd.concat(
        friday_frames.values(),
        ignore_index=True,
    )

    # Apply the same train-overlap removal used by the
    # scenario-tuning experiment.
    friday_clean = remove_train_overlap(
        train=train_raw,
        test=friday_raw,
    )

    clean_hashes = set(
        pd.util.hash_pandas_object(
            friday_clean,
            index=False,
        )
    )

    cleaned_frames = {}

    for filename, frame in friday_frames.items():
        hashes = pd.util.hash_pandas_object(
            frame,
            index=False,
        )

        cleaned_frames[filename] = (
            frame.loc[hashes.isin(clean_hashes)]
            .reset_index(drop=True)
        )

    print("\nPreparing training data...")
    train_df = clean_invalid_values(
        convert_to_binary(train_raw)
    )

    X_train, y_train = split_features_and_target(train_df)

    preprocessor = build_preprocessor(
        X_train,
        scale_numeric=True,
    )

    X_train_processed = preprocessor.fit_transform(X_train)

    scale_pos_weight = (
        (y_train == 0).sum() / (y_train == 1).sum()
    )

    model = XGBClassifier(
        n_estimators=200,
        learning_rate=0.05,
        subsample=0.8,
        colsample_bytree=0.8,
        objective="binary:logistic",
        eval_metric="logloss",
        scale_pos_weight=scale_pos_weight,
        random_state=42,
        n_jobs=-1,
        tree_method="hist",
        **PARAMS,
    )

    print("\nTraining model on Monday–Thursday...")
    start = perf_counter()
    model.fit(X_train_processed, y_train)
    print(f"Training time: {perf_counter() - start:.2f} seconds")

    print("\n=== FRIDAY RESULTS BY SCENARIO ===")
    print(f"Decision threshold: {THRESHOLD:.4f}")

    for filename, raw_df in cleaned_frames.items():
        print(f"\n--- {filename} ---")

        if raw_df.empty:
            print("No rows remaining after overlap removal.")
            continue

        df = clean_invalid_values(
            convert_to_binary(raw_df)
        )

        X_test, y_test = split_features_and_target(df)

        X_test_processed = preprocessor.transform(X_test)

        probabilities = model.predict_proba(
            X_test_processed
        )[:, 1]

        predictions = (
            probabilities >= THRESHOLD
        ).astype("int8")

        y_array = np.asarray(y_test).reshape(-1)

        tn, fp, fn, tp = confusion_matrix(
            y_array,
            predictions,
            labels=[0, 1],
        ).ravel()

        actual_attacks = int((y_array == 1).sum())
        total_rows = len(y_array)

        print(f"Rows: {total_rows}")
        print(f"Actual attacks: {actual_attacks}")
        print(
            f"Actual attack rate: "
            f"{actual_attacks / total_rows:.4%}"
        )
        print(f"Accuracy: {accuracy_score(y_array, predictions):.4f}")
        print(
            f"Macro F1: "
            f"{f1_score(y_array, predictions, average='macro', zero_division=0):.4f}"
        )
        print(
            f"Attack precision: "
            f"{precision_score(y_array, predictions, zero_division=0):.4f}"
        )
        print(
            f"Attack recall: "
            f"{recall_score(y_array, predictions, zero_division=0):.4f}"
        )

        print(f"True negatives: {tn}")
        print(f"False positives: {fp}")
        print(f"False negatives: {fn}")
        print(f"True positives: {tp}")

        print("\nProbability diagnostics:")
        if len(np.unique(y_array)) == 2:
            print_probability_diagnostics(
                y_array,
                probabilities,
            )
        else:
            print(
                "ROC-AUC and Average Precision unavailable: "
                "this scenario contains only one class."
            )

        print("\nClassification report:")
        print(
            classification_report(
                y_array,
                predictions,
                labels=[0, 1],
                target_names=["normal", "attack"],
                digits=4,
                zero_division=0,
            )
        )


if __name__ == "__main__":
    main()
