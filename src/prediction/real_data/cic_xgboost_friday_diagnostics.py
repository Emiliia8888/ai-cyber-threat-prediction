from pathlib import Path
from time import perf_counter
import json

import numpy as np
import pandas as pd

from sklearn.model_selection import train_test_split
from sklearn.metrics import (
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

THRESHOLDS = [0.01, 0.02, 0.05, 0.10, 0.20, 0.30, 0.50, 0.77]

# This is the threshold selected by the original validation experiment.
# It is kept fixed for the per-row Friday predictions.
SELECTED_THRESHOLD = 0.77


def evaluate_thresholds(y_true, probabilities):
    """Evaluate fixed thresholds without selecting one from Friday."""
    y_true = np.asarray(y_true)
    probabilities = np.asarray(probabilities)

    results = []

    for threshold in THRESHOLDS:
        predictions = (probabilities >= threshold).astype("int8")

        tp = int(((y_true == 1) & (predictions == 1)).sum())
        tn = int(((y_true == 0) & (predictions == 0)).sum())
        fp = int(((y_true == 0) & (predictions == 1)).sum())
        fn = int(((y_true == 1) & (predictions == 0)).sum())

        results.append(
            {
                "threshold": float(threshold),
                "attack_precision": float(
                    precision_score(
                        y_true,
                        predictions,
                        pos_label=1,
                        zero_division=0,
                    )
                ),
                "attack_recall": float(
                    recall_score(
                        y_true,
                        predictions,
                        pos_label=1,
                        zero_division=0,
                    )
                ),
                "attack_f1": float(
                    f1_score(
                        y_true,
                        predictions,
                        pos_label=1,
                        zero_division=0,
                    )
                ),
                "detected_attacks": tp,
                "true_negatives": tn,
                "false_positives": fp,
                "missed_attacks": fn,
            }
        )

    return results


def main():
    print("Loading Monday–Thursday training data...")

    train_df = load_files(TRAIN_FILES)
    train_df = train_df.drop_duplicates().copy()

    scenario_files = {
        "Botnet": [TEST_FILES[0]],
        "DDoS": [TEST_FILES[1]],
        "PortScan": [TEST_FILES[2]],
    }

    scenario_frames = {}

    print("\nLoading Friday scenarios...")

    for scenario, filenames in scenario_files.items():
        frame = load_files(filenames)
        frame = frame.drop_duplicates().copy()

        frame = remove_train_overlap(
            train=train_df,
            test=frame,
        )

        scenario_frames[scenario] = frame

        print(
            f"{scenario}: {len(frame):,} rows after "
            "training-overlap removal"
        )

    print("\nCleaning training data...")

    train_df = convert_to_binary(train_df)
    train_df = clean_invalid_values(train_df)

    X_full, y_full = split_features_and_target(train_df)

    X_fit, X_val, y_fit, y_val = train_test_split(
        X_full,
        y_full,
        test_size=0.20,
        random_state=42,
        stratify=y_full,
    )

    negatives = int((y_fit == 0).sum())
    positives = int((y_fit == 1).sum())

    if positives == 0:
        raise ValueError("No attack samples found in training data.")

    scale_pos_weight = negatives / positives

    print(f"\nTraining rows: {len(y_fit):,}")
    print(f"Validation rows: {len(y_val):,}")
    print(f"scale_pos_weight: {scale_pos_weight:.6f}")

    print("\nFitting preprocessing on training data only...")

    preprocessor = build_preprocessor(
        X_fit,
        scale_numeric=False,
    )

    X_fit_processed = preprocessor.fit_transform(X_fit)
    X_val_processed = preprocessor.transform(X_val)

    print(f"Processed training shape: {X_fit_processed.shape}")
    print(f"Processed validation shape: {X_val_processed.shape}")

    print("\nTraining weighted XGBoost...")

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

    # Validation is used only for reporting threshold performance.
    # The threshold list is fixed; Friday results do not select a threshold.
    val_probabilities = model.predict_proba(X_val_processed)[:, 1]

    validation_results = evaluate_thresholds(
        y_val,
        val_probabilities,
    )

    print("\n=== VALIDATION THRESHOLD DIAGNOSTICS ===")
    print(
        "threshold | precision | recall | F1 | "
        "detected | false positives | missed"
    )

    for item in validation_results:
        print(
            f"{item['threshold']:>9.2f} | "
            f"{item['attack_precision']:.4f} | "
            f"{item['attack_recall']:.4f} | "
            f"{item['attack_f1']:.4f} | "
            f"{item['detected_attacks']:>8} | "
            f"{item['false_positives']:>15} | "
            f"{item['missed_attacks']:>6}"
        )

    all_results = {
        "experiment": "weighted_binary_xgboost_friday_diagnostics",
        "train_rows": int(len(y_fit)),
        "validation_rows": int(len(y_val)),
        "scale_pos_weight": float(scale_pos_weight),
        "selected_threshold_from_prior_validation_experiment": (
            SELECTED_THRESHOLD
        ),
        "thresholds": THRESHOLDS,
        "validation": validation_results,
        "friday_scenarios": {},
    }

    prediction_frames = []

    for scenario, original_frame in scenario_frames.items():
        print(f"\nPreparing {scenario}...")

        frame = convert_to_binary(original_frame)
        frame = clean_invalid_values(frame)

        X_scenario, y_scenario = split_features_and_target(frame)

        if set(X_full.columns) != set(X_scenario.columns):
            missing = sorted(set(X_full.columns) - set(X_scenario.columns))
            extra = sorted(set(X_scenario.columns) - set(X_full.columns))

            raise ValueError(
                f"{scenario} feature mismatch. "
                f"Missing: {missing}; unexpected: {extra}"
            )

        X_scenario = X_scenario[X_full.columns]
        X_processed = preprocessor.transform(X_scenario)

        probabilities = model.predict_proba(X_processed)[:, 1]


        # Save predictions together with original, unprocessed feature values.
        prediction_frame = X_scenario.reset_index(drop=True).copy()

        prediction_frame.insert(0, "row_id", np.arange(len(prediction_frame)))
        prediction_frame.insert(0, "scenario", scenario)

        prediction_frame["true_label"] = np.where(
            y_scenario.to_numpy() == 1,
            "Attack",
            "Benign",
        )
        prediction_frame["attack_probability"] = probabilities
        prediction_frame["predicted_attack_at_077"] = (
            probabilities >= SELECTED_THRESHOLD
        ).astype("int8")

        prediction_frames.append(prediction_frame)


        threshold_results = evaluate_thresholds(
            y_scenario,
            probabilities,
        )

        attack_mask = y_scenario.to_numpy() == 1
        benign_mask = y_scenario.to_numpy() == 0

        scenario_result = {
            "rows": int(len(y_scenario)),
            "attack_rows": int(attack_mask.sum()),
            "benign_rows": int(benign_mask.sum()),
            "mean_attack_probability_for_attacks": (
                float(np.mean(probabilities[attack_mask]))
                if attack_mask.any()
                else None
            ),
            "median_attack_probability_for_attacks": (
                float(np.median(probabilities[attack_mask]))
                if attack_mask.any()
                else None
            ),
            "mean_attack_probability_for_benign": (
                float(np.mean(probabilities[benign_mask]))
                if benign_mask.any()
                else None
            ),
            "median_attack_probability_for_benign": (
                float(np.median(probabilities[benign_mask]))
                if benign_mask.any()
                else None
            ),
            "threshold_results": threshold_results,
        }

        all_results["friday_scenarios"][scenario] = scenario_result

        print(f"\n=== {scenario.upper()}: THRESHOLD DIAGNOSTICS ===")
        print(
            "threshold | precision | recall | F1 | "
            "detected attacks | false positives | missed attacks"
        )

        for item in threshold_results:
            print(
                f"{item['threshold']:>9.2f} | "
                f"{item['attack_precision']:.4f} | "
                f"{item['attack_recall']:.4f} | "
                f"{item['attack_f1']:.4f} | "
                f"{item['detected_attacks']:>16} | "
                f"{item['false_positives']:>15} | "
                f"{item['missed_attacks']:>14}"
            )

    REPORTS_DIR.mkdir(parents=True, exist_ok=True)

    report_path = REPORTS_DIR / "cic_xgboost_friday_threshold_diagnostics.json"
    report_path.write_text(
        json.dumps(all_results, indent=2),
        encoding="utf-8",
    )

    predictions_path = REPORTS_DIR / "cic_xgboost_friday_predictions_with_features.csv"

    pd.concat(
        prediction_frames,
        ignore_index=True,
    ).to_csv(
        predictions_path,
        index=False,
    )

    print(f"\nResults saved to: {report_path}")
    print(f"Individual predictions saved to: {predictions_path}")
    print("\nNo saved model artifacts were modified.")


if __name__ == "__main__":
    main()
