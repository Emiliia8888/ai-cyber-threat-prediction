

import json
import joblib
from pathlib import Path
from time import perf_counter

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
REPORTS_DIR = ROOT_DIR / "reports"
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


def main():
    model_path = (
        MODEL_DIR / "cic_multiclass_xgboost_tuning_normalized.joblib"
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
        model_path,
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

    # Split features and target.
    X = df.drop(columns=["Label"])
    y = df["Label"]

    encoder = LabelEncoder()
    y_encoded = encoder.fit_transform(y)

    X_train, X_temp, y_train, y_temp = train_test_split(
        X,
        y_encoded,
        test_size=0.30,
        random_state=42,
        stratify=y_encoded,
    )

    X_val, X_test, y_val, y_test = train_test_split(
        X_temp,
        y_temp,
        test_size=0.50,
        random_state=42,
        stratify=y_temp,
    )

    print(f"\nTraining rows: {len(X_train)}")
    print(f"Validation rows: {len(X_val)}")
    print(f"Test rows: {len(X_test)}")

    # Fit preprocessing on training data only.
    preprocessor = build_preprocessor(
        X_train,
        scale_numeric=False,
    )

    X_train_processed = preprocessor.fit_transform(X_train)
    X_val_processed = preprocessor.transform(X_val)
    X_test_processed = preprocessor.transform(X_test)

    model = XGBClassifier(
        objective="multi:softprob",
        num_class=len(encoder.classes_),
        n_estimators=300,
        max_depth=8,
        learning_rate=0.05,
        subsample=0.8,
        colsample_bytree=0.8,
        random_state=42,
        eval_metric="mlogloss",
        tree_method="hist",
        n_jobs=-1,
    )

    print("\nTraining XGBoost...")
    start_time = perf_counter()

    model.fit(
        X_train_processed,
        y_train,
        eval_set=[(X_val_processed, y_val)],
        verbose=False,
    )

    training_time = perf_counter() - start_time

    # Select XSS threshold using validation data only.
    xss_candidates = [
        index
        for index, name in enumerate(encoder.classes_)
        if "xss" in " ".join(
            str(name).replace(chr(160), " ").split()
        ).lower()
    ]
    if len(xss_candidates) != 1:
        raise ValueError(
            "Expected exactly one XSS class for threshold tuning; "
            f"found {len(xss_candidates)}."
        )
    xss_index = xss_candidates[0]

    val_probabilities = model.predict_proba(X_val_processed)
    val_argmax = val_probabilities.argmax(axis=1)

    threshold_results = [
        (
            f1_score(
                y_val == xss_index,
                (
                    lambda p: (
                        p.__setitem__(
                            val_probabilities[:, xss_index] >= t,
                            xss_index,
                        ),
                        p,
                    )[1]
                )(val_argmax.copy()) == xss_index,
                zero_division=0,
            ),
            t,
        )
        for t in [i / 100 for i in range(10, 99, 2)]
    ]

    best_xss_f1, best_xss_threshold = max(threshold_results)

    print(
        f"Selected XSS threshold: {best_xss_threshold:.2f}; "
        f"validation F1: {best_xss_f1:.4f}"
    )

    # Save the normalized-label model without overwriting an artifact.
    with model_path.open("xb") as model_file:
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

    print(f"Model artifact saved in: {model_path}")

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
        y_test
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
        y_test,
        predictions,
    )
    macro_f1 = f1_score(
        y_test,
        predictions,
        average="macro",
        zero_division=0,
    )
    weighted_f1 = f1_score(
        y_test,
        predictions,
        average="weighted",
        zero_division=0,
    )

    metrics = {
        "model": "XGBoost",
        "test_rows": int(len(y_test)),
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
        y_test,
        predictions,
        labels=list(range(len(encoder.classes_))),
        target_names=encoder.classes_,
        output_dict=True,
        zero_division=0,
    )

    matrix = confusion_matrix(
        y_test,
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
    print("CIC-IDS2017 MULTICLASS XGBOOST TUNING")
    print("=" * 80)
    print(f"\nAccuracy:    {accuracy:.4f}")
    print(f"Macro F1:    {macro_f1:.4f}")
    print(f"Weighted F1: {weighted_f1:.4f}")
    print("\nClassification report:")
    print(
        classification_report(
            y_test,
            predictions,
            target_names=encoder.classes_,
            zero_division=0,
        )
    )


if __name__ == "__main__":
    main()
