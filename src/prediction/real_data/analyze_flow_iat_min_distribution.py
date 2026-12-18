
import numpy as np
import pandas as pd

from scipy.stats import ks_2samp

from compare_infiltration_feature_engineering import (
    FILES,
    OUTPUT_DIR,
)

from evaluate_tcp_sampling_stability import (
    SAMPLE_SEEDS,
    load_tcp_sample,
)


# ============================================================
# CONFIGURATION
# ============================================================

FEATURE = "Flow IAT Min"

DETAILS_FILE = OUTPUT_DIR / "flow_iat_min_distribution_details.csv"
KS_FILE = OUTPUT_DIR / "flow_iat_min_distribution_ks.csv"
SUMMARY_FILE = OUTPUT_DIR / "flow_iat_min_distribution_summary.csv"

CLASS_NAMES = {
    0: "Benign",
    1: "Infiltration",
}


# ============================================================
# DESCRIPTIVE STATISTICS
# ============================================================

def describe_feature(values):
    values = pd.Series(values).replace(
        [np.inf, -np.inf],
        np.nan,
    ).dropna()

    if values.empty:
        raise ValueError("No valid values for Flow IAT Min")

    return {
        "n": len(values),
        "mean": values.mean(),
        "std": values.std(),
        "min": values.min(),
        "q25": values.quantile(0.25),
        "median": values.median(),
        "q75": values.quantile(0.75),
        "q90": values.quantile(0.90),
        "q99": values.quantile(0.99),
        "max": values.max(),
        "zero_pct": (values == 0).mean() * 100,
        "negative_pct": (values < 0).mean() * 100,
    }


# ============================================================
# MAIN
# ============================================================

def main():
    output_files = (DETAILS_FILE, KS_FILE, SUMMARY_FILE)
    existing_outputs = [path for path in output_files if path.exists()]
    if existing_outputs:
        raise FileExistsError(
            "Refusing to overwrite existing outputs: "
            + ", ".join(str(path) for path in existing_outputs)
        )
    missing_inputs = [path for path in FILES.values() if not path.is_file()]
    if missing_inputs:
        raise FileNotFoundError(
            "Required input files not found: "
            + ", ".join(str(path) for path in missing_inputs)
        )
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    details = []
    ks_results = []

    print("=" * 90)
    print("FLOW IAT MIN DISTRIBUTION ANALYSIS")
    print("=" * 90)
    print(f"Feature: {FEATURE}")
    print(f"Sampling seeds: {SAMPLE_SEEDS}")

    for seed in SAMPLE_SEEDS:
        print("\n" + "=" * 90)
        print(f"Sampling seed: {seed}")
        print("=" * 90)

        X1, y1 = load_tcp_sample(FILES["Infil1"], seed)
        X2, y2 = load_tcp_sample(FILES["Infil2"], seed)

        if FEATURE not in X1.columns or FEATURE not in X2.columns:
            raise ValueError(f"{FEATURE} not found in both datasets")

        scenario_data = {
            "Infil1": (X1, y1),
            "Infil2": (X2, y2),
        }

        distributions = {}

        for scenario, (X, y) in scenario_data.items():
            for class_id, class_name in CLASS_NAMES.items():
                mask = y == class_id

                values = (
                    X.loc[mask, FEATURE]
                    .replace([np.inf, -np.inf], np.nan)
                    .dropna()
                )

                distributions[(scenario, class_id)] = values

                stats = describe_feature(values)

                details.append({
                    "sample_seed": seed,
                    "scenario": scenario,
                    "class": class_name,
                    **stats,
                })

                print(
                    f"{scenario:7s} | {class_name:12s} | "
                    f"n={stats['n']:6,d} | "
                    f"median={stats['median']:.4f} | "
                    f"Q25={stats['q25']:.4f} | "
                    f"Q75={stats['q75']:.4f} | "
                    f"zero={stats['zero_pct']:.2f}%"
                )

        # Compare Infil1 vs Infil2 within each class.
        for class_id, class_name in CLASS_NAMES.items():
            values_1 = distributions[("Infil1", class_id)]
            values_2 = distributions[("Infil2", class_id)]

            ks = ks_2samp(
                values_1,
                values_2,
                alternative="two-sided",
                method="auto",
            )

            ks_results.append({
                "sample_seed": seed,
                "class": class_name,
                "infil1_n": len(values_1),
                "infil2_n": len(values_2),
                "ks_statistic": ks.statistic,
                "ks_pvalue": ks.pvalue,
                "infil1_median": values_1.median(),
                "infil2_median": values_2.median(),
                "median_difference": (
                    values_2.median() - values_1.median()
                ),
                "infil1_zero_pct": (
                    values_1.eq(0).mean() * 100
                ),
                "infil2_zero_pct": (
                    values_2.eq(0).mean() * 100
                ),
            })

    # ========================================================
    # SAVE DETAILS
    # ========================================================

    details_df = pd.DataFrame(details)
    ks_df = pd.DataFrame(ks_results)

    details_df.to_csv(DETAILS_FILE, index=False)
    ks_df.to_csv(KS_FILE, index=False)

    # ========================================================
    # SUMMARY ACROSS SEEDS
    # ========================================================

    numeric_columns = [
        "mean",
        "std",
        "median",
        "q25",
        "q75",
        "q90",
        "q99",
        "zero_pct",
        "negative_pct",
    ]

    summary = (
        details_df
        .groupby(["scenario", "class"])[numeric_columns]
        .agg(["mean", "std"])
    )

    summary.columns = [
        f"{column}_{stat}"
        for column, stat in summary.columns
    ]

    summary = summary.reset_index()
    summary.to_csv(SUMMARY_FILE, index=False)

    # ========================================================
    # PRINT RESULTS
    # ========================================================

    print("\n" + "=" * 100)
    print("DISTRIBUTION SUMMARY")
    print("=" * 100)

    print(
        summary.to_string(
            index=False,
            float_format=lambda value: f"{value:.4f}",
        )
    )

    print("\n" + "=" * 100)
    print("KS TEST: INFIL1 VS INFIL2 WITHIN EACH CLASS")
    print("=" * 100)

    print(
        ks_df.to_string(
            index=False,
            float_format=lambda value: f"{value:.6g}",
        )
    )

    print("\n" + "=" * 90)
    print("Saved files:")
    print(DETAILS_FILE)
    print(KS_FILE)
    print(SUMMARY_FILE)

    print("\nExperiment completed.")


if __name__ == "__main__":
    main()
