from pathlib import Path

import pandas as pd

from sklearn.model_selection import train_test_split

from src.prediction.real_data.cic_clean_scenario_split import (
    load_files,
)

from src.prediction.real_data.cic_preprocessing import (
    clean_invalid_values,
)

from src.prediction.real_data.cic_feature_engineering import (
    add_cic_features,
)

DATA_DIR = Path("/Users/emiliia/Desktop/CIC-IDS2017")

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

BF = "Web Attack Brute Force"
XSS = "Web Attack XSS"

MIN_CLASS_COUNT = 100

OUTPUT_DIR = Path(
    "reports/cic_bf_xss_constant_values"
)

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


# --------------------------------------------------
# 1. Load and preprocess data
# --------------------------------------------------

print("Loading data...")

df = load_files(FILES)

df["Label"] = (
    df["Label"]
    .astype(str)
    .str.replace("\uFFFD", " ", regex=False)
    .str.replace(r"\s+", " ", regex=True)
    .str.strip()
)

before = len(df)

df = df.drop_duplicates().copy()

print("Duplicates removed:", before - len(df))

class_counts = df["Label"].value_counts()

valid_classes = class_counts[
    class_counts >= MIN_CLASS_COUNT
].index

df = df[df["Label"].isin(valid_classes)].copy()

df = clean_invalid_values(df)
df = add_cic_features(df)

X = df.drop(columns=["Label"])
y = df["Label"]

# --------------------------------------------------
# 2. Reproduce exact train/test split
# --------------------------------------------------

X_train, _, y_train, _ = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42,
    stratify=y,
)

train = X_train.copy()
train["Label"] = y_train

train = train[
    train["Label"].isin([BF, XSS])
].copy()

print("\nBF/XSS rows:", len(train))


# --------------------------------------------------
# 3. Find features constant in both classes
# --------------------------------------------------

feature_cols = [
    c for c in train.columns
    if c != "Label"
]

results = []

for feature in feature_cols:

    bf_values = train.loc[
        train["Label"] == BF, feature
    ]

    xss_values = train.loc[
        train["Label"] == XSS, feature
    ]

    bf_unique = bf_values.nunique(dropna=False)
    xss_unique = xss_values.nunique(dropna=False)

    if bf_unique <= 1 and xss_unique <= 1:

        bf_value = (
            bf_values.iloc[0]
            if len(bf_values) else None
        )

        xss_value = (
            xss_values.iloc[0]
            if len(xss_values) else None
        )

        if pd.isna(bf_value):
            bf_value = "<NaN>"

        if pd.isna(xss_value):
            xss_value = "<NaN>"

        same_value = (
            (
                pd.isna(bf_value)
                and pd.isna(xss_value)
            )
            or bf_value == xss_value
        )

        results.append({
            "feature": feature,
            "bf_value": bf_value,
            "xss_value": xss_value,
            "same_value": bool(same_value),
            "bf_unique": bf_unique,
            "xss_unique": xss_unique,
        })


# --------------------------------------------------
# 4. Save and display results
# --------------------------------------------------

result_df = pd.DataFrame(results)

result_df = result_df.sort_values(
    ["same_value", "feature"]
)

result_df.to_csv(
    OUTPUT_DIR / "constant_feature_values.csv",
    index=False,
)

print("\n===== CONSTANT FEATURE VALUES =====")

print(
    result_df.to_string(index=False)
)

print("\n===== SUMMARY =====")

print(
    "Constant in both classes:",
    len(result_df)
)

print(
    "Same constant value:",
    int(result_df["same_value"].sum())
)

print(
    "Different constant values:",
    int((~result_df["same_value"]).sum())
)

print("\nSaved to:", OUTPUT_DIR)
