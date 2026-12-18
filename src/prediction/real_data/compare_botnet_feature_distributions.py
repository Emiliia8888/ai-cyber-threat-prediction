import numpy as np
import pandas as pd

from src.prediction.real_data.cic_clean_scenario_split import load_files
from src.prediction.real_data.cic_feature_engineering import add_cic_features
from src.prediction.real_data.cic_multiclass_xgboost_tuning import normalize_labels
from src.prediction.real_data.cic_preprocessing import clean_invalid_values


CSE_PATH = (
    "/Users/emiliia/Desktop/CSE-CIC-IDS2018/"
    "Botnet-Friday-02-03-2018_TrafficForML_CICFlowMeter.parquet"
)


def prepare(df):
    df = normalize_labels(df)
    df = clean_invalid_values(df)
    return add_cic_features(df)


def main():
    print("Loading CIC-IDS2017 Botnet-Friday...")
    old = load_files(["Botnet-Friday-no-metadata.parquet"])
    old = prepare(old)

    print("Loading CSE-CIC-IDS2018 Botnet-Friday...")
    new = pd.read_parquet(CSE_PATH)
    new = prepare(new)

    for name, df in [("CIC-IDS2017", old), ("CSE-CIC-IDS2018", new)]:
        print(f"\n{name} label counts:")
        print(df["Label"].value_counts().to_string())

    old_bot = old[old["Label"] == "Bot"].drop(columns=["Label"])
    new_bot = new[new["Label"] == "Bot"].drop(columns=["Label"])

    common = sorted(set(old_bot.columns) & set(new_bot.columns))
    if len(common) != 103:
        raise ValueError(
            f"Expected 103 common features, found {len(common)}. "
            f"CIC-only={sorted(set(old_bot.columns)-set(new_bot.columns))}; "
            f"CSE-only={sorted(set(new_bot.columns)-set(old_bot.columns))}"
        )

    rows = []
    for feature in common:
        a = pd.to_numeric(old_bot[feature], errors="coerce").replace(
            [np.inf, -np.inf], np.nan
        )
        b = pd.to_numeric(new_bot[feature], errors="coerce").replace(
            [np.inf, -np.inf], np.nan
        )

        a_med, b_med = a.median(), b.median()
        a_q25, a_q75 = a.quantile(0.25), a.quantile(0.75)
        b_q25, b_q75 = b.quantile(0.25), b.quantile(0.75)

        pooled_iqr = max(a_q75 - a_q25, b_q75 - b_q25)
        if pd.isna(a_med) or pd.isna(b_med):
            shift = np.nan
        elif pooled_iqr == 0:
            shift = 0.0 if a_med == b_med else np.inf
        else:
            shift = abs(b_med - a_med) / pooled_iqr

        rows.append({
            "feature": feature,
            "CIC17_median": a_med,
            "CSE18_median": b_med,
            "CIC17_missing_pct": a.isna().mean() * 100,
            "CSE18_missing_pct": b.isna().mean() * 100,
            "median_shift_in_IQR": shift,
        })

    result = pd.DataFrame(rows).sort_values(
        "median_shift_in_IQR", ascending=False, na_position="last"
    )

    print("\nTop 25 Bot-feature distribution shifts:")
    print(result.head(25).to_string(index=False, float_format=lambda x: f"{x:.5g}"))

    print("\nFeatures with largest missingness differences:")
    result["missing_pct_difference"] = (
        result["CSE18_missing_pct"] - result["CIC17_missing_pct"]
    ).abs()
    print(
        result.sort_values("missing_pct_difference", ascending=False)
        .head(15)[[
            "feature", "CIC17_missing_pct",
            "CSE18_missing_pct", "missing_pct_difference"
        ]]
        .to_string(index=False, float_format=lambda x: f"{x:.4f}")
    )


if __name__ == "__main__":
    main()
