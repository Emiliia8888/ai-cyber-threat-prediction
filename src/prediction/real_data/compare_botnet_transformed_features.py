import numpy as np
import pandas as pd

from src.prediction.real_data.cic_clean_scenario_split import load_files
from src.prediction.real_data.cic_multiclass_xgboost_tuning import normalize_labels
from src.prediction.real_data.cic_model_persistence import (
    XGBOOST_TUNING_MODEL_PATH,
    load_cic_model,
)
from src.prediction.real_data.cic_feature_engineering import add_cic_features
from src.prediction.real_data.cic_preprocessing import clean_invalid_values


CSE_PATH = (
    "/Users/emiliia/Desktop/CSE-CIC-IDS2018/"
    "Botnet-Friday-02-03-2018_TrafficForML_CICFlowMeter.parquet"
)


def prepare_bot(df):
    df = normalize_labels(df)
    df = clean_invalid_values(df)
    df = add_cic_features(df)
    return df[df["Label"] == "Bot"].drop(columns=["Label"])


def main():
    artifact = load_cic_model(XGBOOST_TUNING_MODEL_PATH)
    preprocessor = artifact["preprocessor"]

    print("Loading CIC-IDS2017 Botnet-Friday...")
    old = load_files(["Botnet-Friday-no-metadata.parquet"])
    old_bot = prepare_bot(old)

    print("Loading CSE-CIC-IDS2018 Botnet-Friday...")
    new = pd.read_parquet(CSE_PATH)
    new_bot = prepare_bot(new)

    expected = list(preprocessor.feature_names_in_)

    missing_old = sorted(set(expected) - set(old_bot.columns))
    missing_new = sorted(set(expected) - set(new_bot.columns))
    extra_old = sorted(set(old_bot.columns) - set(expected))
    extra_new = sorted(set(new_bot.columns) - set(expected))

    print("\nSchema check:")
    print("CIC17 missing:", missing_old)
    print("CSE18 missing:", missing_new)
    print("CIC17 extra:", extra_old)
    print("CSE18 extra:", extra_new)

    if missing_old or missing_new or extra_old or extra_new:
        raise ValueError("Feature schema mismatch; stopping.")

    old_bot = old_bot.loc[:, expected]
    new_bot = new_bot.loc[:, expected]

    # Transform only: do not fit or refit the preprocessor.
    old_processed = preprocessor.transform(old_bot)
    new_processed = preprocessor.transform(new_bot)

    names = preprocessor.get_feature_names_out()

    def summary(array, dataset_name):
        rows = []
        for i, name in enumerate(names):
            a = np.asarray(array[:, i], dtype=float)
            a = a[np.isfinite(a)]
            if len(a) == 0:
                continue
            rows.append({
                "feature": str(name),
                "median": np.median(a),
                "q95_abs": np.quantile(np.abs(a), 0.95),
                "abs_gt_5_pct": np.mean(np.abs(a) > 5) * 100,
                "abs_gt_10_pct": np.mean(np.abs(a) > 10) * 100,
            })
        return pd.DataFrame(rows).set_index("feature").add_prefix(
            dataset_name + "_"
        )

    a = summary(old_processed, "CIC17")
    b = summary(new_processed, "CSE18")
    result = a.join(b, how="outer")

    result["median_difference"] = (
        result["CSE18_median"] - result["CIC17_median"]
    ).abs()
    result["q95_abs_ratio"] = (
        (result["CSE18_q95_abs"] + 1e-12)
        / (result["CIC17_q95_abs"] + 1e-12)
    )

    print("\nTop 25 features by absolute transformed median difference:")
    print(
        result.sort_values("median_difference", ascending=False)
        .head(25)
        .to_string(float_format=lambda x: f"{x:.5g}")
    )

    print("\nTop 20 features by CSE/CIC 95th-percentile absolute-value ratio:")
    print(
        result.sort_values("q95_abs_ratio", ascending=False)
        .head(20)
        .to_string(float_format=lambda x: f"{x:.5g}")
    )

    print("\nShare of transformed values outside [-5, 5] and [-10, 10]:")
    print(
        result[[
            "CIC17_abs_gt_5_pct", "CSE18_abs_gt_5_pct",
            "CIC17_abs_gt_10_pct", "CSE18_abs_gt_10_pct"
        ]].sort_values("CSE18_abs_gt_10_pct", ascending=False)
        .head(20)
        .to_string(float_format=lambda x: f"{x:.4f}")
    )

    print("\nDiagnostic complete. No model or preprocessor was changed.")


if __name__ == "__main__":
    main()
