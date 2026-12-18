from pathlib import Path

import joblib

from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
)

from src.prediction.real_data.cic_binary_benchmark import prepare_data
from src.prediction.real_data.cic_feature_engineering import add_cic_features
from src.prediction.real_data.cic_preprocessing import clean_invalid_values


ROOT_DIR = Path(__file__).resolve().parents[3]
MODEL_PATH = ROOT_DIR / "models" / "cic_multiclass_xgboost_tuning_normalized.joblib"


def main():
    print("Loading existing XGBoost model...")
    artifact = joblib.load(MODEL_PATH)

    model = artifact["model"]
    preprocessor = artifact["preprocessor"]
    encoder = artifact["label_encoder"]

    xss_index = artifact.get("xss_index")
    xss_threshold = artifact.get("xss_threshold")

    print(f"Model: {type(model).__name__}")
    print(f"Classes: {list(encoder.classes_)}")

    print("\nPreparing the scenario split...")
    _, X_test, _, y_test, _ = prepare_data()

    print(f"Test rows: {len(X_test)}")

    print("\nApplying feature engineering...")
    X_test = clean_invalid_values(X_test)
    X_test = add_cic_features(X_test)

    expected_features = list(preprocessor.feature_names_in_)
    missing = sorted(set(expected_features) - set(X_test.columns))
    extra = sorted(set(X_test.columns) - set(expected_features))

    if missing or extra:
        raise ValueError(
            f"Feature mismatch. Missing: {missing}; unexpected: {extra}"
        )

    X_test = X_test[expected_features]

    print("Transforming test features...")
    X_processed = preprocessor.transform(X_test)

    print("Predicting with saved XGBoost...")
    probabilities = model.predict_proba(X_processed)
    predictions = probabilities.argmax(axis=1)

    if xss_index is not None and xss_threshold is not None:
        predictions[probabilities[:, xss_index] >= xss_threshold] = xss_index

    predicted_labels = encoder.inverse_transform(predictions)

    y_pred_binary = (predicted_labels != "Benign").astype(int)
    y_true_binary = y_test.to_numpy().astype(int)

    print("\n=== XGBOOST BINARY SCENARIO BENCHMARK ===")
    print("Training: Monday–Thursday; testing: Friday")
    print("Saved model used; no retraining.")

    print(f"\nAccuracy: {accuracy_score(y_true_binary, y_pred_binary):.4f}")
    print(f"Macro F1: {f1_score(y_true_binary, y_pred_binary, average='macro'):.4f}")
    print(
        "Weighted F1: "
        f"{f1_score(y_true_binary, y_pred_binary, average='weighted'):.4f}"
    )

    print("\nConfusion matrix (rows=true, columns=predicted):")
    print(confusion_matrix(y_true_binary, y_pred_binary, labels=[0, 1]))

    print("\nClassification report:")
    print(
        classification_report(
            y_true_binary,
            y_pred_binary,
            labels=[0, 1],
            target_names=["normal", "attack"],
            digits=4,
            zero_division=0,
        )
    )


if __name__ == "__main__":
    main()
