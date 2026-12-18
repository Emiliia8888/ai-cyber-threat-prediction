import numpy as np
import pandas as pd

from src.prediction.real_data.cic_clean_scenario_split import load_files
from src.prediction.real_data.cic_multiclass_xgboost_tuning import normalize_labels
from src.prediction.real_data.cic_feature_engineering import add_cic_features
from src.prediction.real_data.cic_preprocessing import clean_invalid_values

CSE_PATH = (
    "/Users/emiliia/Desktop/CSE-CIC-IDS2018/"
    "Botnet-Friday-02-03-2018_TrafficForML_CICFlowMeter.parquet"
)

FLAGS = [
    "SYN Flag Count",
    "RST Flag Count",
    "ECE Flag Count",
    "Total TCP Flags",
    "RST SYN Ratio",
]


def inspect(name, path=None):
    print("\n" + "=" * 75)
    print(name)

    if path is None:
        df = load_files(["Botnet-Friday-no-metadata.parquet"])
    else:
        df = pd.read_parquet(path)

    df = normalize_labels(df)
    df = df[df["Label"] == "Bot"].copy()

    print("Bot rows:", len(df))

    raw_flags = [
        c for c in FLAGS
        if c in df.columns and c != "RST SYN Ratio"
    ]

    print("\nRaw TCP flag distributions:")
    for col in raw_flags:
        print(f"\n{col}:")
        print(df[col].value_counts(dropna=False).head(12).to_string())

    df = clean_invalid_values(df)
    df = add_cic_features(df)

    print("\nEngineered RST SYN Ratio:")
    if "RST SYN Ratio" in df.columns:
        s = pd.to_numeric(df["RST SYN Ratio"], errors="coerce")
        print(s.describe(percentiles=[0.5, 0.9, 0.95, 0.99]).to_string())
        print("NaN:", int(s.isna().sum()))
        print("Infinite:", int(np.isinf(s.to_numpy()).sum()))
        print("Absolute value > 100:", int((s.abs() > 100).sum()))
        print("Absolute value > 1e6:", int((s.abs() > 1e6).sum()))

    print("\nRows with RST > 0 and SYN == 0:")
    if {"RST Flag Count", "SYN Flag Count"}.issubset(df.columns):
        mask = (df["RST Flag Count"] > 0) & (df["SYN Flag Count"] == 0)
        print(int(mask.sum()), "of", len(df))
        if mask.any():
            print(df.loc[mask, ["SYN Flag Count", "RST Flag Count"]].head(10).to_string())


inspect("CIC-IDS2017", None)
inspect("CSE-CIC-IDS2018", CSE_PATH)
