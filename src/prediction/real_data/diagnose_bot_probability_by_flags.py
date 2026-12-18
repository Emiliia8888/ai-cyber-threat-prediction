import numpy as np
import pandas as pd

from src.prediction.real_data.cic_multiclass_xgboost_tuning import normalize_labels
from src.prediction.real_data.cic_model_persistence import (
    XGBOOST_TUNING_MODEL_PATH,
    load_cic_model,
)
from src.prediction.real_data.cic_feature_engineering import add_cic_features
from src.prediction.real_data.cic_preprocessing import clean_invalid_values

PATH = (
    "/Users/emiliia/Desktop/CSE-CIC-IDS2018/"
    "Botnet-Friday-02-03-2018_TrafficForML_CICFlowMeter.parquet"
)


def main():
    artifact = load_cic_model(XGBOOST_TUNING_MODEL_PATH)
    model = artifact["model"]
    preprocessor = artifact["preprocessor"]

    print("Loading CSE-CIC-IDS2018...")
    df = pd.read_parquet(PATH)
    df = normalize_labels(df)

    df = clean_invalid_values(df)
    df = add_cic_features(df)

    labels = df["Label"].astype(str).to_numpy()
    features = df.drop(columns=["Label"])

    expected = list(preprocessor.feature_names_in_)
    if set(features.columns) != set(expected):
        raise ValueError("Feature schema mismatch; stopping.")

    features = features.loc[:, expected]
    transformed = preprocessor.transform(features)

    probabilities = model.predict_proba(transformed)
    encoder = artifact["label_encoder"]
    classes = encoder.inverse_transform(
        np.asarray(model.classes_, dtype=int)
    )

    if "Bot" not in classes:
        raise ValueError(f"Bot class not found: {classes}")

    bot_probability = probabilities[:, list(classes).index("Bot")]
    predicted_class = classes[probabilities.argmax(axis=1)]

    results = pd.DataFrame({
        "actual": labels,
        "predicted": predicted_class,
        "p_bot": bot_probability,
        "RST": df["RST Flag Count"].to_numpy(),
        "ECE": df["ECE Flag Count"].to_numpy(),
        "SYN": df["SYN Flag Count"].to_numpy(),
    })

    results["flag_group"] = (
        "RST=" + results["RST"].astype(str)
        + ", ECE=" + results["ECE"].astype(str)
        + ", SYN=" + results["SYN"].astype(str)
    )

    print("\nActual label x flag group:")
    print(pd.crosstab(results["flag_group"], results["actual"]).to_string())

    print("\nBot probability by actual label and flag group:")
    summary = results.groupby(
        ["actual", "flag_group"], observed=True
    ).agg(
        rows=("p_bot", "size"),
        mean_p_bot=("p_bot", "mean"),
        median_p_bot=("p_bot", "median"),
        max_p_bot=("p_bot", "max"),
        predicted_bot=("predicted", lambda s: int((s == "Bot").sum())),
    ).sort_values(["actual", "rows"], ascending=[True, False])

    print(summary.to_string(float_format=lambda x: f"{x:.8g}"))

    print("\nOverall predictions:")
    print(results["predicted"].value_counts().to_string())

    print("\nNo model or preprocessor was changed.")


if __name__ == "__main__":
    main()
