import numpy as np
import pandas as pd

from src.prediction.real_data.cic_model_persistence import (
    XGBOOST_TUNING_MODEL_PATH,
    load_cic_model,
)
from src.prediction.real_data.cic_feature_engineering import add_cic_features
from src.prediction.real_data.cic_preprocessing import clean_invalid_values

DATA_PATH = (
    "/Users/emiliia/Desktop/CSE-CIC-IDS2018/"
    "Botnet-Friday-02-03-2018_TrafficForML_CICFlowMeter.parquet"
)


def main():
    artifact = load_cic_model(XGBOOST_TUNING_MODEL_PATH)
    model = artifact["model"]
    prep = artifact["preprocessor"]
    encoder = artifact["label_encoder"]

    df = pd.read_parquet(DATA_PATH)
    df["Label"] = (
        df["Label"].astype(str)
        .str.replace("\uFFFD", " ", regex=False)
        .str.replace(r"\s+", " ", regex=True)
        .str.strip()
    )

    df = clean_invalid_values(df)
    df = add_cic_features(df)

    y = df["Label"].to_numpy()
    X = df.drop(columns=["Label"])

    expected = list(prep.feature_names_in_)
    missing = sorted(set(expected) - set(X.columns))
    extra = sorted(set(X.columns) - set(expected))
    print(f"\nInput feature count: {X.shape[1]}")
    print(f"Expected feature count: {len(expected)}")
    print(f"Missing features: {missing}")
    print(f"Extra features: {extra}")
    if missing or extra:
        raise ValueError(
            "Feature schema mismatch. Stopping rather than evaluating "
            "with incompatible inputs."
        )
    X = X.loc[:, expected]
    Xp = prep.transform(X)

    probabilities = model.predict_proba(Xp)
    bot_index = list(encoder.classes_).index("Bot")
    bot_prob = probabilities[:, bot_index]
    predicted = encoder.inverse_transform(probabilities.argmax(axis=1))

    print("\nPredicted class counts:")
    print(pd.Series(predicted).value_counts().to_string())

    print("\nBot probability quantiles by actual label:")
    for label in ["Benign", "Bot"]:
        values = bot_prob[y == label]
        print(f"\nActual {label}: n={len(values)}")
        print(pd.Series(values).quantile(
            [0, 0.25, 0.5, 0.75, 0.90, 0.95, 0.99, 0.999, 1]
        ).to_string())

    print("\nFraction of rows whose Bot probability exceeds each diagnostic level:")
    for threshold in [0.01, 0.05, 0.10, 0.20, 0.42, 0.50, 0.80]:
        benign_rate = (bot_prob[y == "Benign"] >= threshold).mean()
        bot_rate = (bot_prob[y == "Bot"] >= threshold).mean()
        print(
            f"p(Bot) >= {threshold:.2f}: "
            f"Benign={benign_rate:.4%}, Bot={bot_rate:.4%}"
        )

    print("\nDiagnostic only: these levels are NOT selected thresholds.")


if __name__ == "__main__":
    main()
