from pathlib import Path

import numpy as np
import pandas as pd

from evaluate_infiltration_tcp_transfer import FILES, load_tcp_scenario


OUTPUT_DIR = Path("reports/behavior_relabeling_v2")
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

FEATURES = [
    "Fwd IAT Mean",
    "Fwd IAT Total",
    "Fwd IAT Max",
    "Fwd IAT Std",
    "Packet Length Max",
    "Packet Length Variance",
    "Packet Length Std",
    "Bwd Packet Length Max",
    "Bwd IAT Min",
    "Flow IAT Min",
    "Init Bwd Win Bytes",
]

QUANTILES = [0.10, 0.25, 0.50, 0.75, 0.90, 0.95, 0.99]


def analyze_group(X, y, scenario, class_name, class_value):
    subset = X.loc[y == class_value]
    rows = []

    for feature in FEATURES:
        if feature not in subset.columns:
            print(f"WARNING: Missing feature: {feature}")
            continue

        raw = pd.to_numeric(subset[feature], errors="coerce")
        valid = raw.replace([np.inf, -np.inf], np.nan).dropna()

        row = {
            "scenario": scenario,
            "class": class_name,
            "feature": feature,
            "total_rows": len(raw),
            "valid_rows": len(valid),
            "missing_share": raw.isna().mean(),
            "zero_share": (valid == 0).mean() if len(valid) else np.nan,
            "mean": valid.mean(),
            "std": valid.std(),
            "min": valid.min(),
            "max": valid.max(),
        }

        for q in QUANTILES:
            row[f"q{int(q * 100):02d}"] = (
                valid.quantile(q) if len(valid) else np.nan
            )

        rows.append(row)

    return pd.DataFrame(rows)


def main():
    print("Loading TCP scenarios...")

    X1, _, y1 = load_tcp_scenario(FILES["Infil1"])
    X2, _, y2 = load_tcp_scenario(FILES["Infil2"])

    common = [f for f in FEATURES if f in X1.columns and f in X2.columns]

    print(f"\nFeatures analyzed: {len(common)}")
    print(f"Infil1 rows: {len(X1):,}")
    print(f"Infil2 rows: {len(X2):,}")

    results = []

    for scenario, X, y in [
        ("Infil1", X1, y1),
        ("Infil2", X2, y2),
    ]:
        for class_name, class_value in [
            ("Benign", 0),
            ("Infiltration", 1),
        ]:
            results.append(
                analyze_group(X[common], y, scenario, class_name, class_value)
            )

    details = pd.concat(results, ignore_index=True)

    details_path = OUTPUT_DIR / "tcp_feature_quantiles.csv"
    details.to_csv(details_path, index=False)

    # Compare Infil2 against Infil1 separately for each class.
    comparison_rows = []

    for class_name in ["Benign", "Infiltration"]:
        first = details[details["scenario"] == "Infil1"]
        second = details[details["scenario"] == "Infil2"]

        first = first[first["class"] == class_name].set_index("feature")
        second = second[second["class"] == class_name].set_index("feature")

        for feature in common:
            a = first.loc[feature]
            b = second.loc[feature]

            comparison_rows.append({
                "class": class_name,
                "feature": feature,
                "median_infil1": a["q50"],
                "median_infil2": b["q50"],
                "median_change_pct": (
                    (b["q50"] - a["q50"]) / abs(a["q50"]) * 100
                    if a["q50"] != 0 else np.nan
                ),
                "q90_infil1": a["q90"],
                "q90_infil2": b["q90"],
                "q95_infil1": a["q95"],
                "q95_infil2": b["q95"],
                "zero_share_infil1": a["zero_share"],
                "zero_share_infil2": b["zero_share"],
                "missing_infil1": a["missing_share"],
                "missing_infil2": b["missing_share"],
            })

    comparison = pd.DataFrame(comparison_rows)

    comparison_path = OUTPUT_DIR / "tcp_feature_quantile_comparison.csv"
    comparison.to_csv(comparison_path, index=False)

    for class_name in ["Benign", "Infiltration"]:
        print("\n" + "=" * 100)
        print(f"QUANTILE COMPARISON: {class_name}")
        print("=" * 100)

        table = comparison[comparison["class"] == class_name].copy()

        print(
            table[
                [
                    "feature",
                    "median_infil1",
                    "median_infil2",
                    "median_change_pct",
                    "q90_infil1",
                    "q90_infil2",
                    "q95_infil1",
                    "q95_infil2",
                    "zero_share_infil1",
                    "zero_share_infil2",
                ]
            ].to_string(index=False)
        )

    print(f"\nSaved detailed distributions: {details_path}")
    print(f"Saved comparison: {comparison_path}")


if __name__ == "__main__":
    main()
