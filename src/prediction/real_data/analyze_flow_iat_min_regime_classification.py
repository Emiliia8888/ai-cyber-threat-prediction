from __future__ import annotations

import numpy as np
import pandas as pd

from sklearn.dummy import DummyClassifier
from sklearn.ensemble import ExtraTreesClassifier
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
    average_precision_score,
)
from sklearn.model_selection import StratifiedKFold, cross_val_predict

from evaluate_tcp_sampling_stability import SAMPLE_SEEDS

from analyze_infiltration_fp_common_rows import (
    OUTPUT_DIR,
    ASSIGNMENTS_FILE,
    PROFILES_FILE,
    BASELINE,
    ABLATION,
    REMOVED_FEATURE,
    OVERLAP_POLICIES,
    get_variant_rows,
    get_usable_features,
    load_source_scaler,
)

from analyze_infiltration_fp_clusters import (
    RANDOM_STATE,
    CLUSTER_SCALE_CLIP,
)


# ---------------------------------------------------------
# Output
# ---------------------------------------------------------

CLASSIFICATION_OUTPUT_DIR = (
    OUTPUT_DIR.parent / "fp_cluster_flow_iat_regime_classification"
)

METRICS_FILE = (
    CLASSIFICATION_OUTPUT_DIR / "regime_classification_metrics.csv"
)

CONFUSION_FILE = (
    CLASSIFICATION_OUTPUT_DIR / "regime_classification_confusion.csv"
)

PREDICTIONS_FILE = (
    CLASSIFICATION_OUTPUT_DIR / "regime_classification_oof_predictions.csv"
)


# ---------------------------------------------------------
# Experiment configuration
# ---------------------------------------------------------

N_SPLITS = 5

# Binary target:
# 0 = Flow IAT Min <= 1000
# 1 = Flow IAT Min > 1000

THRESHOLD = 1000.0

MODEL_NAMES = (
    "dummy_most_frequent",
    "extra_trees",
)


# ---------------------------------------------------------
# Feature exclusions for variant C
# ---------------------------------------------------------

DIRECTION_FEATURES = {
    "Total Fwd Packets",
    "Total Backward Packets",
    "Fwd Packets Length Total",
    "Bwd Packets Length Total",
    "Fwd Packet Length Max",
    "Fwd Packet Length Mean",
    "Fwd Packet Length Std",
    "Bwd Packet Length Max",
    "Bwd Packet Length Mean",
    "Bwd Packet Length Std",
    "Fwd PSH Flags",
    "Fwd URG Flags",
    "Fwd Header Length",
    "Bwd Header Length",
    "Fwd Packets/s",
    "Bwd Packets/s",
    "Down/Up Ratio",
    "Avg Fwd Segment Size",
    "Avg Bwd Segment Size",
    "Subflow Fwd Packets",
    "Subflow Fwd Bytes",
    "Subflow Bwd Packets",
    "Subflow Bwd Bytes",
    "Init Fwd Win Bytes",
    "Init Bwd Win Bytes",
    "Fwd Act Data Packets",
    "Fwd Seg Size Min",
}

OTHER_IAT_FEATURES = {
    "Flow IAT Mean",
    "Flow IAT Std",
    "Flow IAT Max",
    "Fwd IAT Total",
    "Fwd IAT Mean",
    "Fwd IAT Std",
    "Fwd IAT Max",
    "Fwd IAT Min",
    "Bwd IAT Total",
    "Bwd IAT Mean",
    "Bwd IAT Std",
    "Bwd IAT Max",
    "Bwd IAT Min",
}

EXCLUDED_FEATURES_C = DIRECTION_FEATURES | OTHER_IAT_FEATURES


# ---------------------------------------------------------
# Models
# ---------------------------------------------------------

def make_model(model_name: str):
    if model_name == "dummy_most_frequent":
        return DummyClassifier(
            strategy="most_frequent"
        )

    if model_name == "extra_trees":
        return ExtraTreesClassifier(
            n_estimators=500,
            min_samples_leaf=2,
            max_features=1.0,
            class_weight="balanced",
            random_state=RANDOM_STATE,
            n_jobs=-1,
        )

    raise ValueError(f"Unknown model: {model_name}")


# ---------------------------------------------------------
# Metrics
# ---------------------------------------------------------

def evaluate_predictions(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    y_probability: np.ndarray,
) -> dict:

    return {
        "accuracy": float(
            accuracy_score(y_true, y_pred)
        ),
        "balanced_accuracy": float(
            balanced_accuracy_score(y_true, y_pred)
        ),
        "precision": float(
            precision_score(
                y_true, y_pred, zero_division=0
            )
        ),
        "recall": float(
            recall_score(
                y_true, y_pred, zero_division=0
            )
        ),
        "f1": float(
            f1_score(
                y_true, y_pred, zero_division=0
            )
        ),
        "roc_auc": float(
            roc_auc_score(y_true, y_probability)
        ),
        "average_precision": float(
            average_precision_score(
                y_true, y_probability
            )
        ),
    }


# ---------------------------------------------------------
# Main experiment
# ---------------------------------------------------------

def run():

    output_files = (
        METRICS_FILE,
        CONFUSION_FILE,
        PREDICTIONS_FILE,
    )

    if any(path.exists() for path in output_files):
        raise FileExistsError(
            "Regime-classification output already exists. "
            "Refusing to overwrite."
        )

    input_files = (
        ASSIGNMENTS_FILE,
        PROFILES_FILE,
    )

    missing = [
        path for path in input_files
        if not path.is_file()
    ]

    if missing:
        raise FileNotFoundError(
            "Required input files not found: "
            + ", ".join(str(path) for path in missing)
        )

    assignments = pd.read_csv(ASSIGNMENTS_FILE)
    profiles = pd.read_csv(PROFILES_FILE)

    metric_results = []
    confusion_results = []
    prediction_results = []

    for seed in SAMPLE_SEEDS:

        print(f"\n{'=' * 70}")
        print(f"SEED {seed}")
        print(f"{'=' * 70}")

        source_features, _, scaler = load_source_scaler(seed)

        feature_positions = {
            name: i
            for i, name in enumerate(source_features)
        }

        for policy in OVERLAP_POLICIES:

            print(f"\nPolicy: {policy}")

            baseline = get_variant_rows(
                assignments,
                seed,
                BASELINE,
                policy,
            )

            ablation = get_variant_rows(
                assignments,
                seed,
                ABLATION,
                policy,
            )

            ablation_ids = set(
                ablation["target_row_id"]
            )

            common_ids = baseline.loc[
                baseline["target_row_id"].isin(ablation_ids),
                "target_row_id",
            ].tolist()

            if len(common_ids) < N_SPLITS:
                print(
                    f"Skipping: only {len(common_ids)} common FPs"
                )
                continue

            baseline_features = get_usable_features(
                profiles,
                seed,
                BASELINE,
                policy,
            )

            ablation_features = get_usable_features(
                profiles,
                seed,
                ABLATION,
                policy,
            )

            ablation_set = set(ablation_features)

            common_features = [
                feature
                for feature in baseline_features
                if feature in ablation_set
                and feature != REMOVED_FEATURE
            ]

            if REMOVED_FEATURE not in baseline_features:
                raise ValueError(
                    f"{REMOVED_FEATURE} unavailable: "
                    f"seed={seed}, policy={policy}"
                )

            control_features = [
                feature
                for feature in common_features
                if feature not in EXCLUDED_FEATURES_C
            ]

            if not control_features:
                raise ValueError(
                    f"No usable C features: "
                    f"seed={seed}, policy={policy}"
                )

            missing_features = [
                feature
                for feature in control_features
                if feature not in feature_positions
            ]

            if missing_features:
                raise ValueError(
                    "Missing source features: "
                    + ", ".join(missing_features)
                )

            rows = (
                baseline
                .set_index("target_row_id")
                .loc[common_ids]
            )

            X_raw = rows[source_features].to_numpy(
                dtype=float
            )

            if not np.isfinite(X_raw).all():
                raise ValueError(
                    f"Non-finite input data: "
                    f"seed={seed}, policy={policy}"
                )

            # Reuse the source-train-fitted scaler.
            X_scaled = scaler.transform(X_raw)

            if not np.isfinite(X_scaled).all():
                raise ValueError(
                    f"Non-finite scaled data: "
                    f"seed={seed}, policy={policy}"
                )

            control_indices = [
                feature_positions[feature]
                for feature in control_features
            ]

            X_control = np.clip(
                X_scaled[:, control_indices],
                -CLUSTER_SCALE_CLIP,
                CLUSTER_SCALE_CLIP,
            )

            flow_iat_min_raw = rows[
                REMOVED_FEATURE
            ].to_numpy(dtype=float)

            if (
                not np.isfinite(flow_iat_min_raw).all()
                or (flow_iat_min_raw < 0).any()
            ):
                raise ValueError(
                    "Flow IAT Min contains invalid values"
                )

            # 0 = small; 1 = non-small.
            y = (
                flow_iat_min_raw > THRESHOLD
            ).astype(int)

            class_counts = np.bincount(
                y,
                minlength=2,
            )

            if class_counts.min() < N_SPLITS:
                raise ValueError(
                    "Insufficient samples for stratified CV: "
                    f"seed={seed}, policy={policy}, "
                    f"class_counts={class_counts.tolist()}"
                )

            n_samples = len(y)

            print(
                f"C features: {len(control_features)}; "
                f"common FPs: {n_samples}; "
                f"small: {class_counts[0]}; "
                f"non-small: {class_counts[1]}"
            )

            cv = StratifiedKFold(
                n_splits=N_SPLITS,
                shuffle=True,
                random_state=RANDOM_STATE,
            )

            for model_name in MODEL_NAMES:

                model = make_model(model_name)

                # Out-of-fold class predictions.
                predictions = cross_val_predict(
                    model,
                    X_control,
                    y,
                    cv=cv,
                    method="predict",
                    n_jobs=None,
                )

                # Out-of-fold probabilities for ROC AUC
                # and average precision.
                probabilities = cross_val_predict(
                    model,
                    X_control,
                    y,
                    cv=cv,
                    method="predict_proba",
                    n_jobs=None,
                )

                if not np.isfinite(probabilities).all():
                    raise ValueError(
                        f"Non-finite probabilities: {model_name}"
                    )

                # Classes are encoded as 0 and 1.
                positive_probabilities = probabilities[:, 1]

                metrics = evaluate_predictions(
                    y,
                    predictions,
                    positive_probabilities,
                )

                metric_results.append({
                    "sample_seed": seed,
                    "overlap_policy": policy,
                    "model": model_name,
                    "n_common_fp": n_samples,
                    "n_control_features": len(control_features),
                    "n_small": int(class_counts[0]),
                    "n_non_small": int(class_counts[1]),
                    "threshold": THRESHOLD,
                    "n_cv_splits": N_SPLITS,
                    **metrics,
                })

                tn, fp, fn, tp = confusion_matrix(
                    y,
                    predictions,
                    labels=[0, 1],
                ).ravel()

                confusion_results.append({
                    "sample_seed": seed,
                    "overlap_policy": policy,
                    "model": model_name,
                    "tn": int(tn),
                    "fp": int(fp),
                    "fn": int(fn),
                    "tp": int(tp),
                })

                print(
                    f"{model_name}: "
                    f"balanced_accuracy="
                    f"{metrics['balanced_accuracy']:.4f}; "
                    f"F1={metrics['f1']:.4f}; "
                    f"ROC_AUC={metrics['roc_auc']:.4f}; "
                    f"AP={metrics['average_precision']:.4f}"
                )

                for row_id, actual, predicted, probability in zip(
                    rows.index,
                    y,
                    predictions,
                    positive_probabilities,
                ):
                    prediction_results.append({
                        "target_row_id": row_id,
                        "sample_seed": seed,
                        "overlap_policy": policy,
                        "model": model_name,
                        "flow_iat_min_raw": float(
                            flow_iat_min_raw[
                                len(prediction_results) * 0
                            ]
                        ) if False else None,
                        "actual_regime": int(actual),
                        "predicted_regime": int(predicted),
                        "probability_non_small": float(
                            probability
                        ),
                        "correct": bool(
                            actual == predicted
                        ),
                    })

                # Fill the actual raw values in the same
                # row order, without relying on global offsets.
                for result in prediction_results[-n_samples:]:
                    row_position = rows.index.get_loc(
                        result["target_row_id"]
                    )
                    result["flow_iat_min_raw"] = float(
                        flow_iat_min_raw[row_position]
                    )

    if not metric_results:
        raise RuntimeError(
            "No classification results produced"
        )

    metrics_df = pd.DataFrame(metric_results)
    confusion_df = pd.DataFrame(confusion_results)
    predictions_df = pd.DataFrame(prediction_results)

    CLASSIFICATION_OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    outputs = (
        (METRICS_FILE, metrics_df),
        (CONFUSION_FILE, confusion_df),
        (PREDICTIONS_FILE, predictions_df),
    )

    for output_path, dataframe in outputs:
        dataframe.to_csv(
            output_path,
            index=False,
            mode="x",
        )
        print(f"Created: {output_path}")

    print("\nREGIME-CLASSIFICATION EXPERIMENT COMPLETED")

    print("\nAggregate metrics:")
    print(
        metrics_df.groupby("model").agg(
            n_runs=("balanced_accuracy", "count"),
            mean_accuracy=("accuracy", "mean"),
            mean_balanced_accuracy=(
                "balanced_accuracy", "mean"
            ),
            mean_precision=("precision", "mean"),
            mean_recall=("recall", "mean"),
            mean_f1=("f1", "mean"),
            mean_roc_auc=("roc_auc", "mean"),
            mean_average_precision=(
                "average_precision", "mean"
            ),
        ).to_string()
    )


if __name__ == "__main__":
    run()
