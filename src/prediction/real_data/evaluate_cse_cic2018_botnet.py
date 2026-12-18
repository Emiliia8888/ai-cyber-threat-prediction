from pathlib import Path

import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    precision_score,
    recall_score,
    f1_score,
)

from src.prediction.real_data.cic_model_persistence import (
    XGBOOST_TUNING_MODEL_PATH,
    load_cic_model,
)
from src.prediction.real_data.cic_feature_engineering import (
    add_cic_features,
)
from src.prediction.real_data.cic_preprocessing import (
    clean_invalid_values,
)


DATA_PATH = Path(
    "/Users/emiliia/Desktop/CSE-CIC-IDS2018/"
    "Botnet-Friday-02-03-2018_TrafficForML_CICFlowMeter.parquet"
)


def normalize_label(value):
    return " ".join(str(value).replace("\uFFFD", " ").split()).strip()


def main():
    print("=" * 72)
    print("CSE-CIC-IDS2018 BOTNET — EXTERNAL EVALUATION")
    print("=" * 72)

    if not DATA_PATH.exists():
        raise FileNotFoundError(f"Dataset not found: {DATA_PATH}")

    artifact = load_cic_model(XGBOOST_TUNING_MODEL_PATH)
    model = artifact["model"]
    preprocessor = artifact["preprocessor"]
    encoder = artifact["label_encoder"]

    print(f"Model: {type(model).__name__}")
    print(f"Dataset: {DATA_PATH.name}")
    print(f"Model classes: {list(encoder.classes_)}")

    df = pd.read_parquet(DATA_PATH)
    print(f"\nOriginal shape: {df.shape}")

    if "Label" not in df.columns:
        raise ValueError("Dataset does not contain a Label column.")

    df["Label"] = df["Label"].map(normalize_label)

    print("\nActual label distribution:")
    print(df["Label"].value_counts(dropna=False).to_string())

    unknown_labels = sorted(set(df["Label"].dropna()) - set(encoder.classes_))
    if unknown_labels:
        raise ValueError(f"Labels absent from model encoder: {unknown_labels}")

    # Match the feature preparation order used during model training.
    df = clean_invalid_values(df)
    df = add_cic_features(df)

    X = df.drop(columns=["Label"])
    y_true = df["Label"]

    expected_columns = list(preprocessor.feature_names_in_)
    missing = sorted(set(expected_columns) - set(X.columns))
    extra = sorted(set(X.columns) - set(expected_columns))

    print(f"\nInput feature count: {X.shape[1]}")
    print(f"Expected feature count: {len(expected_columns)}")
    print(f"Missing features: {missing}")
    print(f"Extra features: {extra}")

    if missing or extra:
        raise ValueError(
            "Feature schema mismatch. Stopping rather than evaluating "
            "with incompatible inputs."
        )

    # Reorder by the exact columns seen when the preprocessor was fitted.
    X = X.loc[:, expected_columns]

    X_processed = preprocessor.transform(X)
    print(f"Processed shape: {X_processed.shape}")

    if X_processed.shape[1] != model.n_features_in_:
        raise ValueError(
            f"Model expects {model.n_features_in_} features, "
            f"but preprocessing produced {X_processed.shape[1]}."
        )

    # Use argmax without tuning any threshold on the CSE-CIC-IDS2018 data.
    probabilities = model.predict_proba(X_processed)
    predictions_encoded = probabilities.argmax(axis=1)
    y_pred = encoder.inverse_transform(predictions_encoded)

    print("\n" + "=" * 72)
    print("OVERALL MULTICLASS RESULTS")
    print("=" * 72)
    print(f"Accuracy: {accuracy_score(y_true, y_pred):.4f}")
    print(
        classification_report(
            y_true,
            y_pred,
            labels=list(encoder.classes_),
            zero_division=0,
        )
    )

    # Treat Bot as the positive class; all other predictions are non-Bot.
    actual_bot = (y_true.to_numpy() == "Bot")
    predicted_bot = (y_pred == "Bot")

    print("=" * 72)
    print("BOT CLASS — ONE-VS-REST")
    print("=" * 72)
    print(f"Precision: {precision_score(actual_bot, predicted_bot, zero_division=0):.4f}")
    print(f"Recall:    {recall_score(actual_bot, predicted_bot, zero_division=0):.4f}")
    print(f"F1:        {f1_score(actual_bot, predicted_bot, zero_division=0):.4f}")
    print(f"Actual Bot rows:    {int(actual_bot.sum())}")
    print(f"Predicted Bot rows: {int(predicted_bot.sum())}")
    print("Confusion matrix (rows=actual [non-Bot, Bot], columns=predicted [non-Bot, Bot]):")
    print(confusion_matrix(actual_bot, predicted_bot, labels=[False, True]))

    print("\nEvaluation finished. The model artifact was not modified.")


if __name__ == "__main__":
    main()
