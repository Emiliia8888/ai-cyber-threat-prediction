import pandas as pd

from src.prediction.real_data.cic_clean_scenario_split import load_files
from src.prediction.real_data.cic_multiclass_xgboost_tuning import normalize_labels

CSE_PATH = (
    "/Users/emiliia/Desktop/CSE-CIC-IDS2018/"
    "Botnet-Friday-02-03-2018_TrafficForML_CICFlowMeter.parquet"
)

FLAGS = ["SYN Flag Count", "RST Flag Count", "ECE Flag Count"]


def summarize(name, df):
    df = normalize_labels(df)

    print("\n" + "=" * 70)
    print(name)

    for label in ["Benign", "Bot"]:
        subset = df[df["Label"] == label]
        print(f"\n{label}: {len(subset):,} rows")

        if subset.empty:
            continue

        for col in FLAGS:
            if col not in subset.columns:
                print(f"{col}: MISSING")
                continue

            counts = subset[col].value_counts(dropna=False)
            percentages = subset[col].value_counts(
                dropna=False, normalize=True
            ) * 100

            print(f"\n{col}:")
            table = pd.DataFrame({
                "count": counts,
                "percent": percentages,
            })
            print(table.to_string(float_format=lambda x: f"{x:.4f}"))


old = load_files(["Botnet-Friday-no-metadata.parquet"])
new = pd.read_parquet(CSE_PATH)

summarize("CIC-IDS2017 Friday", old)
summarize("CSE-CIC-IDS2018 Botnet Friday", new)
