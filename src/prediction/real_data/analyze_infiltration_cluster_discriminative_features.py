from pathlib import Path

import numpy as np
import pandas as pd


BASE_DIR = Path("reports/behavior_relabeling_v2/fp_cluster_common_rows")

PROFILES_PATH = BASE_DIR / "common_row_cluster_profiles.csv"
MAPPING_PATH = BASE_DIR / "common_row_cluster_label_mapping.csv"

DETAIL_PATH = BASE_DIR / "infiltration_cluster_discriminative_features.csv"
SUMMARY_PATH = BASE_DIR / "infiltration_cluster_discriminative_features_summary.csv"

TARGET_K = 3
EXPECTED_GROUPS = 3


def load_inputs():
    profiles = pd.read_csv(PROFILES_PATH)
    mapping = pd.read_csv(MAPPING_PATH)

    required_profile_columns = {
        "sample_seed", "overlap_policy", "k", "model",
        "cluster", "feature", "cluster_n", "median", "p25", "p75",
    }
    required_mapping_columns = {
        "sample_seed", "overlap_policy", "k",
        "baseline_cluster", "ablation_original_cluster",
        "ari", "row_label_agreement",
    }

    missing_profiles = required_profile_columns - set(profiles.columns)
    missing_mapping = required_mapping_columns - set(mapping.columns)

    if missing_profiles:
        raise ValueError(f"Missing profile columns: {sorted(missing_profiles)}")

    if missing_mapping:
        raise ValueError(f"Missing mapping columns: {sorted(missing_mapping)}")

    profiles = profiles[profiles["k"] == TARGET_K].copy()
    mapping = mapping[mapping["k"] == TARGET_K].copy()

    profiles["cluster"] = profiles["cluster"].astype(int)
    mapping["baseline_cluster"] = mapping["baseline_cluster"].astype(int)
    mapping["ablation_original_cluster"] = (
        mapping["ablation_original_cluster"].astype(int)
    )

    return profiles, mapping


def analyze_one_run(profiles, mapping, seed, policy):
    run_profiles = profiles[
        (profiles["sample_seed"] == seed)
        & (profiles["overlap_policy"] == policy)
    ]

    run_mapping = mapping[
        (mapping["sample_seed"] == seed)
        & (mapping["overlap_policy"] == policy)
    ]

    baseline_flow = run_profiles[
        (run_profiles["model"] == "baseline")
        & (run_profiles["feature"] == "Flow IAT Min")
    ].copy()

    ablation_profiles = run_profiles[
        run_profiles["model"] == "ablation"
    ].copy()

    if len(baseline_flow) != EXPECTED_GROUPS:
        raise ValueError(
            f"Seed {seed}, {policy}: expected 3 baseline Flow IAT Min "
            f"profiles, found {len(baseline_flow)}"
        )

    if len(run_mapping) != EXPECTED_GROUPS:
        raise ValueError(
            f"Seed {seed}, {policy}: expected 3 mapping rows, "
            f"found {len(run_mapping)}"
        )

    if not np.allclose(run_mapping["ari"], 1.0):
        raise ValueError(f"ARI is not 1.0 for seed {seed}, {policy}")

    if not np.allclose(run_mapping["row_label_agreement"], 1.0):
        raise ValueError(
            f"Row agreement is not 1.0 for seed {seed}, {policy}"
        )

    # Establish semantic order using baseline Flow IAT Min:
    # low -> intermediate -> high.
    baseline_flow = baseline_flow.sort_values("median").reset_index(drop=True)

    mapping_by_baseline = run_mapping.set_index("baseline_cluster")[
        "ablation_original_cluster"
    ].to_dict()

    ordered_ablation_clusters = []

    for _, row in baseline_flow.iterrows():
        baseline_cluster = int(row["cluster"])

        if baseline_cluster not in mapping_by_baseline:
            raise ValueError(
                f"Missing mapping for baseline cluster {baseline_cluster}"
            )

        ordered_ablation_clusters.append(
            int(mapping_by_baseline[baseline_cluster])
        )

    feature_names = sorted(
        set(ablation_profiles["feature"].unique()) - {"Flow IAT Min"}
    )

    results = []

    for feature in feature_names:
        feature_rows = ablation_profiles[
            ablation_profiles["feature"] == feature
        ].set_index("cluster")

        medians = []
        iqrs = []
        counts = []

        for cluster in ordered_ablation_clusters:
            if cluster not in feature_rows.index:
                raise ValueError(
                    f"Missing profile for feature {feature}, "
                    f"cluster {cluster}, seed {seed}, policy {policy}"
                )

            row = feature_rows.loc[cluster]

            medians.append(float(row["median"]))
            iqrs.append(float(row["p75"] - row["p25"]))
            counts.append(int(row["cluster_n"]))

        median_range = max(medians) - min(medians)

        total_count = sum(counts)

        if total_count:
            weighted_within_iqr = sum(
                iqr * count for iqr, count in zip(iqrs, counts)
            ) / total_count
        else:
            weighted_within_iqr = np.nan

        if weighted_within_iqr > 0:
            separation_ratio = median_range / weighted_within_iqr
        else:
            separation_ratio = np.nan

        # Spearman correlation between Flow IAT Min group order
        # (low, intermediate, high) and this feature's group medians.
        order = pd.Series([0, 1, 2], dtype=float)
        values = pd.Series(medians, dtype=float)

        if values.nunique() > 1:
            spearman_rho = order.corr(values, method="spearman")
        else:
            spearman_rho = np.nan

        results.append({
            "sample_seed": seed,
            "overlap_policy": policy,
            "k": TARGET_K,
            "feature": feature,
            "n_total": total_count,
            "low_group_n": counts[0],
            "intermediate_group_n": counts[1],
            "high_group_n": counts[2],
            "low_group_median": medians[0],
            "intermediate_group_median": medians[1],
            "high_group_median": medians[2],
            "median_range": median_range,
            "weighted_within_iqr": weighted_within_iqr,
            "robust_separation_ratio": separation_ratio,
            "spearman_rho": spearman_rho,
        })

    return results


def build_summary(detail):
    summary = (
        detail.groupby("feature")
        .agg(
            n_runs=("sample_seed", "nunique"),
            median_separation_ratio=("robust_separation_ratio", "median"),
            mean_separation_ratio=("robust_separation_ratio", "mean"),
            min_separation_ratio=("robust_separation_ratio", "min"),
            max_separation_ratio=("robust_separation_ratio", "max"),
            median_spearman_rho=("spearman_rho", "median"),
            positive_rho_fraction=(
                "spearman_rho",
                lambda x: (x.dropna() > 0).mean() if x.notna().any() else np.nan,
            ),
            negative_rho_fraction=(
                "spearman_rho",
                lambda x: (x.dropna() < 0).mean() if x.notna().any() else np.nan,
            ),
            low_group_median=("low_group_median", "median"),
            intermediate_group_median=("intermediate_group_median", "median"),
            high_group_median=("high_group_median", "median"),
            median_range=("median_range", "median"),
            weighted_within_iqr=("weighted_within_iqr", "median"),
        )
        .reset_index()
    )

    summary = summary.sort_values(
        ["median_separation_ratio", "median_spearman_rho"],
        ascending=[False, False],
        na_position="last",
    )

    return summary


def main():
    profiles, mapping = load_inputs()

    run_keys = (
        profiles[["sample_seed", "overlap_policy"]]
        .drop_duplicates()
        .sort_values(["sample_seed", "overlap_policy"])
    )

    all_results = []

    for _, run in run_keys.iterrows():
        seed = int(run["sample_seed"])
        policy = run["overlap_policy"]

        results = analyze_one_run(
            profiles,
            mapping,
            seed,
            policy,
        )

        all_results.extend(results)

        print(
            f"Completed seed={seed}, policy={policy}, "
            f"features={len(results)}"
        )

    detail = pd.DataFrame(all_results)
    summary = build_summary(detail)

    DETAIL_PATH.parent.mkdir(parents=True, exist_ok=True)

    detail.to_csv(DETAIL_PATH, index=False)
    summary.to_csv(SUMMARY_PATH, index=False)

    print("\n" + "=" * 80)
    print("TOP 20 DISCRIMINATIVE FEATURES")
    print("=" * 80)

    columns = [
        "feature",
        "median_separation_ratio",
        "median_spearman_rho",
        "positive_rho_fraction",
        "negative_rho_fraction",
        "low_group_median",
        "intermediate_group_median",
        "high_group_median",
    ]

    print(summary[columns].head(20).to_string(index=False))

    print("\n" + "=" * 80)
    print("OUTPUT")
    print("=" * 80)
    print(DETAIL_PATH)
    print(SUMMARY_PATH)
    print(f"\nTotal runs: {len(run_keys)}")
    print(f"Detailed comparisons: {len(detail)}")
    print(f"Unique features: {detail['feature'].nunique()}")


if __name__ == "__main__":
    main()
