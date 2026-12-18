from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import ks_2samp


from evaluate_infiltration_tcp_transfer import FILES, load_tcp_scenario
from compare_infiltration_feature_engineering import EXCLUDED_COLUMNS


OUTPUT_DIR = Path("reports/behavior_relabeling_v2")
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

FEATURES = None

def benjamini_hochberg(pvalues):
    """Benjamini-Hochberg FDR correction."""
    pvalues = np.asarray(pvalues, dtype=float)
    n = len(pvalues)

    order = np.argsort(pvalues)
    sorted_p = pvalues[order]

    adjusted = sorted_p * n / np.arange(1, n + 1)

    # Enforce monotonicity from right to left.
    adjusted = np.minimum.accumulate(adjusted[::-1])[::-1]
    adjusted = np.clip(adjusted, 0, 1)

    result = np.empty(n, dtype=float)
    result[order] = adjusted

    return result

def robust_effect_size(a, b):
    """Difference in medians scaled by pooled IQR."""
    a = np.asarray(a, dtype=float)
    b = np.asarray(b, dtype=float)

    q25_a, q75_a = np.nanpercentile(a, [25, 75])
    q25_b, q75_b = np.nanpercentile(b, [25, 75])

    pooled_iqr = np.sqrt(
        (np.nanpercentile(a, 75) - np.nanpercentile(a, 25)) ** 2
        + (np.nanpercentile(b, 75) - np.nanpercentile(b, 25)) ** 2
    ) / np.sqrt(2)

    if pooled_iqr == 0 or not np.isfinite(pooled_iqr):
        return np.nan

    return (np.nanmedian(b) - np.nanmedian(a)) / pooled_iqr


def analyze_feature_shift(X1, y1, X2, y2, class_name, class_value):
    mask1 = y1 == class_value
    mask2 = y2 == class_value

    data1 = X1.loc[mask1]
    data2 = X2.loc[mask2]

    print(f"\n{'=' * 90}")
    print(f"FEATURE SHIFT: {class_name}")
    print(f"Infil1 n={len(data1):,} | Infil2 n={len(data2):,}")
    print("=" * 90)

    results = []

    for feature in X1.columns:
        a = pd.to_numeric(data1[feature], errors="coerce").replace(
            [np.inf, -np.inf], np.nan
        ).dropna()

        b = pd.to_numeric(data2[feature], errors="coerce").replace(
            [np.inf, -np.inf], np.nan
        ).dropna()

        if len(a) < 2 or len(b) < 2:
            continue

        ks = ks_2samp(a, b)

        results.append({
            "class": class_name,
            "feature": feature,
            "n_infil1": len(a),
            "n_infil2": len(b),
            "median_infil1": a.median(),
            "median_infil2": b.median(),
            "mean_infil1": a.mean(),
            "mean_infil2": b.mean(),
            "iqr_infil1": a.quantile(0.75) - a.quantile(0.25),
            "iqr_infil2": b.quantile(0.75) - b.quantile(0.25),
            "median_effect_iqr": robust_effect_size(a, b),
            "ks_statistic": ks.statistic,
            "ks_pvalue": ks.pvalue,
        })

    result = pd.DataFrame(results)

    if result.empty:
        return result

    result["ks_pvalue_adj"] = benjamini_hochberg(
    result["ks_pvalue"]
)

    result["abs_ks"] = result["ks_statistic"].abs()
    result["abs_median_effect_iqr"] = result["median_effect_iqr"].abs()

    result = result.sort_values("ks_statistic", ascending=False)

    print("\nTOP 15 FEATURES BY KS STATISTIC:")
    print(
        result[
            [
                "feature",
                "median_infil1",
                "median_infil2",
                "median_effect_iqr",
                "ks_statistic",
                "ks_pvalue_adj",
            ]
        ].head(15).to_string(index=False)
    )

    return result


def main():
    print("Loading TCP scenarios...")

    X1, _, y1 = load_tcp_scenario(FILES["Infil1"])
    X2, _, y2 = load_tcp_scenario(FILES["Infil2"])

    # Align columns defensively.
    common_features = sorted(set(X1.columns) & set(X2.columns))
    X1 = X1[common_features].copy()
    X2 = X2[common_features].copy()

    print(f"\nCommon features: {len(common_features)}")
    print(f"Infil1 rows: {len(X1):,}")
    print(f"Infil2 rows: {len(X2):,}")

    benign = analyze_feature_shift(
        X1, y1, X2, y2,
        class_name="Benign",
        class_value=0,
    )

    infiltration = analyze_feature_shift(
        X1, y1, X2, y2,
        class_name="Infiltration",
        class_value=1,
    )

    combined = pd.concat([benign, infiltration], ignore_index=True)

    details_path = OUTPUT_DIR / "tcp_feature_shift_details.csv"
    combined.to_csv(details_path, index=False)

    summary = (
        combined.groupby("class")
        .agg(
            features_tested=("feature", "count"),
            median_ks=("ks_statistic", "median"),
            mean_ks=("ks_statistic", "mean"),
            features_fdr_significant=("ks_pvalue_adj", lambda x: (x < 0.05).sum()),
            median_abs_effect=("abs_median_effect_iqr", "median"),
            features_large_shift=("abs_ks", lambda x: (x >= 0.20).sum()),
        )
        .reset_index()
    )

    summary_path = OUTPUT_DIR / "tcp_feature_shift_summary.csv"
    summary.to_csv(summary_path, index=False)

    print("\n" + "=" * 90)
    print("SUMMARY")
    print("=" * 90)
    print(summary.to_string(index=False))

    print(f"\nSaved details: {details_path}")
    print(f"Saved summary: {summary_path}")


if __name__ == "__main__":
    main()
