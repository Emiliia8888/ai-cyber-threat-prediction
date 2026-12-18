
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import mannwhitneyu


DATA_DIR = Path.home() / "Desktop" / "CSE-CIC-IDS2018"
OUTPUT_DIR = Path("reports/behavior_relabeling_v2")

FILES = {
    "Infil1": "Infil1-Wednesday-28-02-2018_TrafficForML_CICFlowMeter.parquet",
    "Infil2": "Infil2-Thursday-01-03-2018_TrafficForML_CICFlowMeter.parquet",
}

SAMPLE_PER_CLASS = 20_000
RANDOM_STATE = 42


def benjamini_hochberg(p_values):
    """Benjamini-Hochberg FDR correction, ignoring invalid p-values."""
    p_values = np.asarray(p_values, dtype=float)

    result = np.full(len(p_values), np.nan)

    # Only finite p-values participate in the correction.
    valid_mask = np.isfinite(p_values)
    valid_p = p_values[valid_mask]

    if len(valid_p) == 0:
        return result

    n = len(valid_p)

    order = np.argsort(valid_p)
    ranked = valid_p[order]

    adjusted = ranked * n / np.arange(1, n + 1)

    # Enforce monotonicity from largest rank to smallest.
    adjusted = np.minimum.accumulate(adjusted[::-1])[::-1]
    adjusted = np.clip(adjusted, 0, 1)

    corrected = np.empty(n)
    corrected[order] = adjusted

    result[valid_mask] = corrected

    return result

def cliffs_delta(x, y):
    """
    Cliff's delta:
    positive = values in x tend to be larger than values in y.
    Uses Mann-Whitney U, including ties.
    """
    n_x = len(x)
    n_y = len(y)

    if n_x == 0 or n_y == 0:
        return np.nan

    u_statistic = mannwhitneyu(
        x, y, alternative="two-sided"
    ).statistic

    return (2 * u_statistic / (n_x * n_y)) - 1


def load_scenario(scenario, filename):
    path = DATA_DIR / filename

    print(f"\nLoading {scenario}: {path.name}")

    df = pd.read_parquet(path)

    df["Label"] = (
        df["Label"]
        .astype(str)
        .str.strip()
        .str.lower()
    )

    # UDP only
    df = df[df["Protocol"] == 17].copy()

    benign = df[df["Label"] == "benign"]
    infiltration = df[
        df["Label"].isin(["infilteration", "infiltration"])
    ]

    print(f"UDP Benign available: {len(benign):,}")
    print(f"UDP Infiltration available: {len(infiltration):,}")

    if len(benign) < SAMPLE_PER_CLASS:
        raise ValueError(
            f"{scenario}: not enough Benign UDP records"
        )

    if len(infiltration) < SAMPLE_PER_CLASS:
        raise ValueError(
            f"{scenario}: not enough Infiltration UDP records"
        )

    benign = benign.sample(
        n=SAMPLE_PER_CLASS,
        random_state=RANDOM_STATE
    )

    infiltration = infiltration.sample(
        n=SAMPLE_PER_CLASS,
        random_state=RANDOM_STATE
    )

    benign["target"] = 0
    infiltration["target"] = 1

    data = pd.concat(
        [benign, infiltration],
        ignore_index=True
    )

    # Numeric model features only.
    excluded = {
        "Protocol",
        "Label",
        "target",
    }

    features = [
        col for col in data.columns
        if col not in excluded
        and pd.api.types.is_numeric_dtype(data[col])
    ]

    print(f"Numeric features: {len(features)}")
    print(f"Balanced sample: {len(data):,}")

    return data, features


def analyze_scenario(scenario, filename):
    data, features = load_scenario(scenario, filename)

    benign = data[data["target"] == 0]
    infiltration = data[data["target"] == 1]

    results = []

    for feature in features:
        x = infiltration[feature].replace(
            [np.inf, -np.inf], np.nan
        ).dropna()

        y = benign[feature].replace(
            [np.inf, -np.inf], np.nan
        ).dropna()

        if len(x) == 0 or len(y) == 0:
            continue

        try:
            test = mannwhitneyu(
                x,
                y,
                alternative="two-sided",
                method="asymptotic"
            )

            delta = cliffs_delta(x.to_numpy(), y.to_numpy())

        except (ValueError, FloatingPointError):
            continue

        results.append({
            "scenario": scenario,
            "feature": feature,
            "benign_median": y.median(),
            "infiltration_median": x.median(),
            "median_difference": x.median() - y.median(),
            "benign_mean": y.mean(),
            "infiltration_mean": x.mean(),
            "mann_whitney_u": test.statistic,
            "p_value": test.pvalue,
            "cliffs_delta": delta,
            "abs_cliffs_delta": abs(delta),
            "benign_n": len(y),
            "infiltration_n": len(x),
        })

    result = pd.DataFrame(results)

    result["p_adjusted_bh"] = benjamini_hochberg(
        result["p_value"].to_numpy()
    )

    result["significant_bh_0_05"] = (
        result["p_adjusted_bh"] < 0.05
    )

    result = result.sort_values(
        ["abs_cliffs_delta", "p_adjusted_bh"],
        ascending=[False, True]
    ).reset_index(drop=True)

    output_file = OUTPUT_DIR / (
        f"{scenario.lower()}_infiltration_feature_statistics.csv"
    )

    result.to_csv(output_file, index=False)

    print(f"\n{scenario} — TOP 20 FEATURES")
    print(
        result[
            [
                "feature",
                "benign_median",
                "infiltration_median",
                "cliffs_delta",
                "p_adjusted_bh",
                "significant_bh_0_05",
            ]
        ].head(20).to_string(index=False)
    )

    print(
        f"\nSignificant features after BH correction: "
        f"{result['significant_bh_0_05'].sum()} / {len(result)}"
    )

    print(f"Saved: {output_file}")

    return result


def main():
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    all_results = []

    for scenario, filename in FILES.items():
        result = analyze_scenario(scenario, filename)
        all_results.append(result)

    combined = pd.concat(all_results, ignore_index=True)

    # Compare feature effect sizes between scenarios.
    comparison = combined.pivot(
        index="feature",
        columns="scenario",
        values="cliffs_delta"
    ).reset_index()

    comparison["effect_difference"] = (
        comparison["Infil2"] - comparison["Infil1"]
    )

    comparison["abs_effect_difference"] = (
        comparison["effect_difference"].abs()
    )

    comparison = comparison.sort_values(
        "abs_effect_difference",
        ascending=False
    )

    comparison_file = (
        OUTPUT_DIR / "infiltration_feature_cross_scenario_comparison.csv"
    )

    comparison.to_csv(comparison_file, index=False)

    print("\n" + "=" * 90)
    print("CROSS-SCENARIO FEATURE COMPARISON")
    print("=" * 90)

    print(
        comparison.head(20).to_string(index=False)
    )

    # Features with a meaningful effect in both scenarios
    common_signal = comparison[
        (comparison["Infil1"].abs() >= 0.147)
        & (comparison["Infil2"].abs() >= 0.147)
    ].copy()

    same_direction = common_signal[
        np.sign(common_signal["Infil1"])
        == np.sign(common_signal["Infil2"])
    ]

    print("\nFeatures with at least small effect in BOTH scenarios:")
    print(len(common_signal))

    print("Features with the same effect direction in both:")
    print(len(same_direction))

    print(f"\nSaved comparison: {comparison_file}")


if __name__ == "__main__":
    main()
