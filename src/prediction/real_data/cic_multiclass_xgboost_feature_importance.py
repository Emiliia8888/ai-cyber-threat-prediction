
import json
import os
import tempfile
from pathlib import Path
from time import perf_counter

import joblib
import pandas as pd
from xgboost import XGBClassifier

from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
)
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder

from src.prediction.real_data.cic_clean_scenario_split import load_files
from src.prediction.real_data.cic_feature_engineering import add_cic_features
from src.prediction.real_data.cic_preprocessing import (
    build_preprocessor,
    clean_invalid_values,
)


FILES = [
    "Benign-Monday-no-metadata.parquet",
    "Bruteforce-Tuesday-no-metadata.parquet",
    "DoS-Wednesday-no-metadata.parquet",
    "Infiltration-Thursday-no-metadata.parquet",
    "WebAttacks-Thursday-no-metadata.parquet",
    "Botnet-Friday-no-metadata.parquet",
    "DDoS-Friday-no-metadata.parquet",
    "Portscan-Friday-no-metadata.parquet",
]

MIN_CLASS_COUNT = 100

ROOT_DIR = Path(__file__).resolve().parents[3]
REPORTS_DIR = ROOT_DIR / "reports" / "xgboost_feature_importance"
MODEL_DIR = ROOT_DIR / "models"


def normalize_labels(df):
    result = df.copy()
    result["Label"] = (
        result["Label"]
        .astype(str)
        .str.replace("\uFFFD", " ", regex=False)
        .str.replace(r"\s+", " ", regex=True)
        .str.strip()
    )
    return result


def save_model_json_exclusively(model, output_path):
    output_path = Path(output_path)
    temp_path = None

    try:
        file_descriptor, temp_name = tempfile.mkstemp(
            dir=output_path.parent,
            suffix=".json",
        )
        os.close(file_descriptor)
        temp_path = Path(temp_name)

        model.save_model(str(temp_path))

        # Atomic creation: fail if the destination already exists.
        os.link(temp_path, output_path)

    finally:
        if temp_path is not None:
            temp_path.unlink(missing_ok=True)


def main():
    model_json_path = (
        MODEL_DIR / "cic_multiclass_xgboost_tuning.json"
    )
    artifact_path = (
        MODEL_DIR / "cic_multiclass_xgboost_tuning.joblib"
    )

    importance_path = (
        REPORTS_DIR / "cic_multiclass_xgboost_feature_importance.csv"
    )
    probability_path = (
        REPORTS_DIR / "cic_multiclass_xgboost_tuning_probabilities.csv"
    )
    confusion_path = (
        REPORTS_DIR / "cic_multiclass_xgboost_tuning_confusion_matrix.csv"
    )
    metrics_path = (
        REPORTS_DIR / "cic_multiclass_xgboost_tuning_metrics.json"
    )
    classification_path = (
        REPORTS_DIR
        / "cic_multiclass_xgboost_tuning_classification_report.json"
    )

    output_paths = [
        model_json_path,
        artifact_path,
        importance_path,
        probability_path,
        confusion_path,
        metrics_path,
        classification_path,
    ]

    existing_paths = [
        path for path in output_paths if path.exists()
    ]

    if existing_paths:
        existing_list = "\n".join(
            str(path.relative_to(ROOT_DIR))
            for path in existing_paths
        )
        raise FileExistsError(
            "Refusing to overwrite existing output files:\n"
            f"{existing_list}"
        )

    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)

    print("Loading CIC-IDS2017...")
    df = load_files(FILES)
    print(f"Initial dataset size: {len(df)}")

    # Normalize labels before removing exact duplicates.
    df = normalize_labels(df)

    # Remove exact duplicates after label normalization.
    df = df.drop_duplicates().copy()
    print(f"After duplicate removal: {len(df)}")

    # Remove classes with fewer than 100 samples.
    class_counts = df["Label"].value_counts()
    rare_classes = class_counts[
        class_counts < MIN_CLASS_COUNT
    ].index.tolist()

    print("\nRemoving rare classes:")
    for class_name in rare_classes:
        print(
            f"{class_name}: "
            f"{class_counts[class_name]} samples"
        )

    df = df[
        ~df["Label"].isin(rare_classes)
    ].copy()

    print(
        f"\nAfter rare-class removal: "
        f"{len(df)}"
    )

    print("\nClass distribution:")
    print(df["Label"].value_counts())

    # Clean invalid numeric values.
    df = clean_invalid_values(df)

    # Feature engineering.
    print("\nApplying feature engineering...")
    df = add_cic_features(df)

    X = df.drop(columns=["Label"])
    y = df["Label"]

    print(f"\nFeature count: {X.shape[1]}")

    # Stratified train/validation/test split.
    # Final proportions: 64% train, 16% validation, 20% test.
    X_train_val, X_test, y_train_val, y_test = train_test_split(
        X,
        y,
        test_size=0.20,
        random_state=42,
        stratify=y,
    )

    X_train, X_val, y_train, y_val = train_test_split(
        X_train_val,
        y_train_val,
        test_size=0.20,
        random_state=42,
        stratify=y_train_val,
    )

    print(f"\nTrain size:      {len(X_train)}")
    print(f"Validation size: {len(X_val)}")
    print(f"Test size:       {len(X_test)}")

    # Encode target classes using training labels only.
    encoder = LabelEncoder()
    y_train_encoded = encoder.fit_transform(y_train)
    y_val_encoded = encoder.transform(y_val)
    y_test_encoded = encoder.transform(y_test)

    print("\nClasses:")
    for index, class_name in enumerate(encoder.classes_):
        print(f"{index}: {class_name}")

    # Fit preprocessing on training data only to prevent leakage.
    print("\nPreprocessing data...")
    preprocessor = build_preprocessor(
        X_train,
        scale_numeric=True,
    )

    X_train_processed = preprocessor.fit_transform(X_train)
    X_val_processed = preprocessor.transform(X_val)
    X_test_processed = preprocessor.transform(X_test)

    print(f"Processed train shape: {X_train_processed.shape}")
    print(f"Processed validation shape: {X_val_processed.shape}")
    print(f"Processed test shape: {X_test_processed.shape}")

    # Model.
    print("\nTraining XGBoost...")
    model = XGBClassifier(
        n_estimators=100,
        max_depth=6,
        learning_rate=0.1,
        subsample=0.8,
        colsample_bytree=0.8,
        objective="multi:softprob",
        num_class=len(encoder.classes_),
        eval_metric="mlogloss",
        random_state=42,
        n_jobs=-1,
        tree_method="hist",
    )

    start_time = perf_counter()

    sample_weights = [
        (
            3.0
            if "xss" in " ".join(
                str(encoder.classes_[label])
                .replace(chr(160), " ")
                .split()
            ).lower()
            else 1.0
        )
        for label in y_train_encoded
    ]

    model.fit(
        X_train_processed,
        y_train_encoded,
        sample_weight=sample_weights,
        eval_set=[(X_val_processed, y_val_encoded)],
        verbose=False,
    )

    training_time = perf_counter() - start_time
    print(f"Training time: {training_time:.2f} seconds")

    xss_index = next(
        index
        for index, name in enumerate(encoder.classes_)
        if "xss" in " ".join(
            str(name).replace(chr(160), " ").split()
        ).lower()
    )

    val_probabilities = model.predict_proba(X_val_processed)
    val_argmax = val_probabilities.argmax(axis=1)

    threshold_results = []

    for threshold in [i / 100 for i in range(10, 99, 2)]:
        val_predictions = val_argmax.copy()
        val_predictions[
            val_probabilities[:, xss_index] >= threshold
        ] = xss_index

        threshold_f1 = f1_score(
            y_val_encoded == xss_index,
            val_predictions == xss_index,
            zero_division=0,
        )

        threshold_results.append((threshold_f1, threshold))

    best_xss_f1, best_xss_threshold = max(threshold_results)

    # Save XGBoost model JSON without overwriting an existing artifact.
    save_model_json_exclusively(
        model,
        model_json_path,
    )

    # Save the trained model and preprocessing artifacts exclusively.
    with artifact_path.open("xb") as model_file:
        joblib.dump(
            {
                "model": model,
                "preprocessor": preprocessor,
                "label_encoder": encoder,
                "xss_index": int(xss_index),
                "xss_threshold": float(best_xss_threshold),
            },
            model_file,
        )

    # Export gain importance using names after preprocessing.
    feature_names = preprocessor.get_feature_names_out()
    gain_scores = model.get_booster().get_score(
        importance_type="gain"
    )

    importance = pd.DataFrame(
        {
            "feature": feature_names,
            "gain": [
                float(gain_scores.get(f"f{i}", 0.0))
                for i in range(len(feature_names))
            ],
        }
    ).sort_values("gain", ascending=False)

    importance.to_csv(
        importance_path,
        index=False,
        mode="x",
    )

    print(f"Model artifact saved: {artifact_path}")
    print(f"Feature importance saved: {importance_path}")
    print(
        f"Selected XSS threshold: {best_xss_threshold:.2f}; "
        f"validation F1: {best_xss_f1:.4f}"
    )

    probabilities = model.predict_proba(X_test_processed)
    predictions = probabilities.argmax(axis=1)

    predictions[
        probabilities[:, xss_index] >= best_xss_threshold
    ] = xss_index

    probability_columns = [
        f"probability_{name}" for name in encoder.classes_
    ]

    probability_report = pd.DataFrame(
        probabilities,
        columns=probability_columns,
    )

    probability_report["true_label"] = encoder.inverse_transform(
        y_test_encoded
    )
    probability_report["predicted_label"] = encoder.inverse_transform(
        predictions
    )

    probability_report.to_csv(
        probability_path,
        index=False,
        mode="x",
    )

    # Metrics.
    accuracy = accuracy_score(
        y_test_encoded,
        predictions,
    )
    macro_f1 = f1_score(
        y_test_encoded,
        predictions,
        average="macro",
        zero_division=0,
    )
    weighted_f1 = f1_score(
        y_test_encoded,
        predictions,
        average="weighted",
        zero_division=0,
    )

    metrics = {
        "model": "XGBoost",
        "test_rows": int(len(y_test_encoded)),
        "feature_count": int(X_test_processed.shape[1]),
        "training_time_seconds": round(training_time, 2),
        "accuracy": float(accuracy),
        "macro_f1": float(macro_f1),
        "weighted_f1": float(weighted_f1),
        "xss_threshold_selected_on_validation": float(
            best_xss_threshold
        ),
        "xss_validation_f1_at_selected_threshold": float(
            best_xss_f1
        ),
    }

    report = classification_report(
        y_test_encoded,
        predictions,
        labels=list(range(len(encoder.classes_))),
        target_names=encoder.classes_,
        output_dict=True,
        zero_division=0,
    )

    matrix = confusion_matrix(
        y_test_encoded,
        predictions,
        labels=list(range(len(encoder.classes_))),
    )

    pd.DataFrame(
        matrix,
        index=encoder.classes_,
        columns=encoder.classes_,
    ).to_csv(
        confusion_path,
        mode="x",
    )

    with metrics_path.open("x", encoding="utf-8") as file:
        json.dump(metrics, file, indent=2)

    with classification_path.open(
        "x",
        encoding="utf-8",
    ) as file:
        json.dump(report, file, indent=2, ensure_ascii=False)

    print(f"\nXGBoost reports saved in: {REPORTS_DIR}")
    print("CIC-IDS2017 MULTICLASS XGBOOST FEATURE IMPORTANCE")
    print("=" * 80)
    print(f"\nAccuracy:    {accuracy:.4f}")
    print(f"Macro F1:    {macro_f1:.4f}")
    print(f"Weighted F1: {weighted_f1:.4f}")
    print("\nClassification report:")
    print(
        classification_report(
            y_test_encoded,
            predictions,
            target_names=encoder.classes_,
            zero_division=0,
        )
    )


if __name__ == "__main__":
    main()
