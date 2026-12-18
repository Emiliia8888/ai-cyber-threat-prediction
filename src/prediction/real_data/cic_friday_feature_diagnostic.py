import numpy as np
import pandas as pd

from src.prediction.real_data.cic_clean_scenario_split import (
    TRAIN_FILES,
    TEST_FILES,
    TARGET,
    load_files,
    normalize_labels,
)

FEATURES = [
    "Bwd Packet Length Std",
    "Packet Length Std",
    "Packet Length Variance",
    "Bwd Packet Length Mean",
    "Bwd Packet Length Max",
    "Packet Length Mean",
    "Packet Length Max",
    "Flow IAT Mean",
    "Flow IAT Max",
    "Fwd IAT Mean",
    "Fwd IAT Max",
    "Flow Duration",
    "Flow Packets/s",
    "Flow Bytes/s",
    "Total Fwd Packets",
    "Total Backward Packets",
    "Init Fwd Win Bytes",
    "Init Bwd Win Bytes",
]


def clean_frame(df):
    df = normalize_labels(df).drop_duplicates().copy()
    numeric = df.select_dtypes(include=np.number).columns
    df[numeric] = df[numeric].replace([np.inf, -np.inf], np.nan)
    return df


def summarize(df, label):
    rows = []
    for feature in FEATURES:
        if feature not in df.columns:
            continue
        values = pd.to_numeric(df[feature], errors="coerce")
        rows.append({
            "dataset": label,
            "feature": feature,
            "rows": len(df),
            "missing_pct": round(values.isna().mean() * 100, 3),
            "zero_pct": round(values.eq(0).mean() * 100, 3),
            "median": values.median(),
            "p90": values.quantile(0.90),
        })
    return rows


def main():
    print("Loading Mon–Thursday training data...")
    train = clean_frame(load_files(TRAIN_FILES))

    # Remove rows duplicated by features against training data from Friday.
    feature_cols = [c for c in train.columns if c != TARGET]
    train_hashes = set(
        pd.util.hash_pandas_object(train[feature_cols], index=False)
    )

    results = []

    train_attacks = train.loc[train[TARGET] != "Benign"]
    results += summarize(train_attacks, "Train attacks Mon–Thu")
    results += summarize(
        train.loc[train[TARGET] == "Benign"],
        "Train benign Mon–Thu",
    )

    for filename in TEST_FILES:
        scenario = clean_frame(load_files([filename]))
        hashes = pd.util.hash_pandas_object(
            scenario[feature_cols], index=False
        )
        scenario = scenario.loc[~hashes.isin(train_hashes)].copy()

        attacks = scenario.loc[scenario[TARGET] != "Benign"]
        benign = scenario.loc[scenario[TARGET] == "Benign"]

        scenario_name = filename.replace("-Friday-no-metadata.parquet", "")
        results += summarize(attacks, f"{scenario_name} attacks")
        results += summarize(benign, f"{scenario_name} benign")

    report = pd.DataFrame(results)
    pd.set_option("display.max_rows", 200)
    pd.set_option("display.width", 220)
    pd.set_option("display.max_columns", None)

    print("\n=== FEATURE DIAGNOSTICS ===")
    print(report.to_string(index=False))

    output = "reports/cic_friday_feature_diagnostic.csv"
    report.to_csv(output, index=False)
    print(f"\nSaved report: {output}")


if __name__ == "__main__":
    main()
