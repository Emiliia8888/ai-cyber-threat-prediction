from pathlib import Path

import numpy as np
import pandas as pd


BASE_DIR = Path("reports/behavior_relabeling_v2/fp_cluster_common_rows")

DISCRIMINATIVE_FILE = (
    BASE_DIR / "infiltration_cluster_discriminative_features.csv"
)
PROFILES_FILE = BASE_DIR / "common_row_cluster_profiles.csv"

DETAILS_OUT = BASE_DIR / "infiltration_behavior_profile_stability.csv"
SUMMARY_OUT = (
    BASE_DIR / "infiltration_behavior_profile_stability_summary.csv"
)
POLICY_OUT = (
    BASE_DIR / "infiltration_behavior_profile_policy_comparison.csv"
)

K = 3
KEY_FEATURE = "Flow IAT Min"

FOCUS_FEATURES = [
    "Flow Duration",
    "Flow IAT Max",
    "Flow IAT Std",
    "Flow IAT Mean",
    "Idle Max",
    "Idle Mean",
    "Idle Min",
    "Active Max",
    "Active Mean",
    "Active Min",
    "Bwd IAT Max",
    "Total Backward Packets",
    "Total Fwd Packets",
    "Total Length of Fwd Packets",
    "Total Length of Bwd Packets",
    "Fwd Packet Length Max",
    "Bwd Packet Length Max",
    "Packet Length Mean",
    "Packet Length Std",
    "Packet Length Variance",
    "Flow Packets/s",
    "Flow Bytes/s",
]


def require_columns(df, columns, filename):
    missing = sorted(set(columns) - set(df.columns))
    if missing:
        raise ValueError(
            f"{filename}: missing columns: {missing}"
        )


def load_inputs():
    for path in [DISCRIMINATIVE_FILE, PROFILES_FILE]:
        if not path.exists():
            raise FileNotFoundError(path)

    discriminative = pd.read_csv(DISCRIMINATIVE_FILE)
    profiles = pd.read_csv(PROFILES_FILE)

    require_columns(
        discriminative,
        [
            "sample_seed",
            "overlap_policy",
            "k",
            "feature",
            "median_range",
            "weighted_within_iqr",
            "robust_separation_ratio",
            "spearman_rho",
        ],
        DISCRIMINATIVE_FILE.name,
    )

    require_columns(
        profiles,
        [
            "sample_seed",
            "overlap_policy",
            "model",
            "k",
            "cluster",
            "feature",
            "cluster_n",
            "zero_fraction",
            "median",
            "p25",
            "p75",
            "p90",
        ],
        PROFILES_FILE.name,
    )

    discriminative = discriminative[
        (discriminative["k"] == K)
        & (discriminative["feature"].isin(FOCUS_FEATURES))
    ].copy()

    profiles = profiles[
        profiles["k"] == K
    ].copy()

    return discriminative, profiles


def build_ordered_profiles(profiles):
    """
    The profile CSV already contains aligned baseline/ablation cluster IDs.
    Determine semantic order from baseline Flow IAT Min medians.
    Do not apply Hungarian mapping again.
    """

    baseline_key = profiles[
        (profiles["model"] == "baseline")
        & (profiles["feature"] == KEY_FEATURE)
    ].copy()

    if baseline_key.empty:
        raise ValueError(
            f"No baseline {KEY_FEATURE!r} profiles found."
        )

    semantic_rows = []
    group_names = ["low", "intermediate", "high"]

    for (seed, policy), group in baseline_key.groupby(
        ["sample_seed", "overlap_policy"],
        sort=True,
    ):
        group = group.sort_values(
            ["median", "cluster"],
            kind="stable",
        )

        if len(group) != K:
            raise ValueError(
                f"Expected {K} baseline clusters for seed={seed}, "
                f"policy={policy}; found {len(group)}"
            )

        for rank, (_, row) in enumerate(group.iterrows()):
            semantic_rows.append(
                {
                    "sample_seed": seed,
                    "overlap_policy": policy,
                    "cluster": row["cluster"],
                    "ordered_group": group_names[rank],
                    "flow_iat_min_median": row["median"],
                }
            )

    semantic = pd.DataFrame(semantic_rows)

    ablation = profiles[
        profiles["model"] == "ablation"
    ].copy()

    ordered = ablation.merge(
        semantic,
        on=["sample_seed", "overlap_policy", "cluster"],
        how="inner",
        validate="many_to_one",
    )

    expected = (
        ablation[
            ["sample_seed", "overlap_policy", "cluster"]
        ].drop_duplicates().shape[0]
    )

    actual = (
        ordered[
            ["sample_seed", "overlap_policy", "cluster"]
        ].drop_duplicates().shape[0]
    )

    if actual != expected:
        raise ValueError(
            f"Expected {expected} mapped cluster profiles, got {actual}."
        )

    return ordered


def build_details(discriminative, profiles):
    profile_values = profiles[
        profiles["feature"].isin(FOCUS_FEATURES)
    ].copy()

    profile_values = profile_values.rename(
        columns={
            "median": "profile_median",
            "p25": "profile_p25",
            "p75": "profile_p75",
            "p90": "profile_p90",
            "cluster_n": "profile_cluster_n",
            "zero_fraction": "profile_zero_fraction",
        }
    )

    metrics = [
        "profile_median",
        "profile_p25",
        "profile_p75",
        "profile_p90",
        "profile_cluster_n",
        "profile_zero_fraction",
    ]

    wide = profile_values.pivot_table(
        index=["sample_seed", "overlap_policy", "feature"],
        columns="ordered_group",
        values=metrics,
        aggfunc="first",
    )

    wide.columns = [
        f"{metric}_{group}"
        for metric, group in wide.columns
    ]

    wide = wide.reset_index()

    details = discriminative.merge(
        wide,
        on=["sample_seed", "overlap_policy", "feature"],
        how="left",
        validate="one_to_one",
    )

    return details


def classify_pattern(row):
    values = [
        row["profile_median_low"],
        row["profile_median_intermediate"],
        row["profile_median_high"],
    ]

    if any(pd.isna(value) for value in values):
        return "missing"

    low, middle, high = values

    if low == middle == high:
        return "no_median_difference"

    if low < middle < high:
        return "low_to_high_increasing"

    if low > middle > high:
        return "low_to_high_decreasing"

    if middle > low and middle > high:
        return "intermediate_peak"

    if middle < low and middle < high:
        return "intermediate_valley"

    if high > low and high > middle:
        return "high_group_highest"

    if high < low and high < middle:
        return "high_group_lowest"

    if low > middle and low > high:
        return "low_group_highest"

    if low < middle and low < high:
        return "low_group_lowest"

    return "mixed_or_tied"


def summarize(details):
    rows = []

    for feature, group in details.groupby("feature", sort=True):
        patterns = group.apply(classify_pattern, axis=1)
        counts = patterns.value_counts()

        dominant_pattern = (
            counts.index[0] if len(counts) else "unknown"
        )
        dominant_count = int(counts.iloc[0]) if len(counts) else 0

        profile_medians = group[
            [
                "profile_median_low",
                "profile_median_intermediate",
                "profile_median_high",
            ]
        ]

        profile_range = (
            profile_medians.max(axis=1)
            - profile_medians.min(axis=1)
        )

        rows.append(
            {
                "feature": feature,
                "n_runs": len(group),
                "dominant_pattern": dominant_pattern,
                "dominant_pattern_count": dominant_count,
                "dominant_pattern_fraction": (
                    dominant_count / len(group)
                    if len(group)
                    else np.nan
                ),
                "profile_median_range_median": profile_range.median(),
                "profile_median_range_min": profile_range.min(),
                "profile_median_range_max": profile_range.max(),
                "discriminative_separation_ratio_median": group[
                    "robust_separation_ratio"
                ].median(),
                "low_group_zero_fraction_mean": group[
                    "profile_zero_fraction_low"
                ].mean(),
                "intermediate_group_zero_fraction_mean": group[
                    "profile_zero_fraction_intermediate"
                ].mean(),
                "high_group_zero_fraction_mean": group[
                    "profile_zero_fraction_high"
                ].mean(),
                "low_group_profile_median_median": group[
                    "profile_median_low"
                ].median(),
                "intermediate_group_profile_median_median": group[
                    "profile_median_intermediate"
                ].median(),
                "high_group_profile_median_median": group[
                    "profile_median_high"
                ].median(),
            }
        )

    return pd.DataFrame(rows).sort_values(
        [
            "dominant_pattern_fraction",
            "profile_median_range_median",
        ],
        ascending=[False, False],
    )


def compare_policies(details):
    keys = ["sample_seed", "feature"]

    value_columns = [
        "profile_median_low",
        "profile_median_intermediate",
        "profile_median_high",
        "profile_zero_fraction_low",
        "profile_zero_fraction_intermediate",
        "profile_zero_fraction_high",
        "profile_cluster_n_low",
        "profile_cluster_n_intermediate",
        "profile_cluster_n_high",
    ]

    kept = details[
        details["overlap_policy"] == "overlap_kept"
    ][keys + value_columns]

    removed = details[
        details["overlap_policy"] == "overlap_removed"
    ][keys + value_columns]

    merged = kept.merge(
        removed,
        on=keys,
        how="inner",
        suffixes=("_kept", "_removed"),
        validate="one_to_one",
    )

    for column in value_columns:
        left = f"{column}_kept"
        right = f"{column}_removed"

        merged[f"{column}_absolute_difference"] = (
            merged[left] - merged[right]
        ).abs()

    return merged


def main():
    discriminative, profiles = load_inputs()

    ordered_profiles = build_ordered_profiles(profiles)

    details = build_details(
        discriminative,
        ordered_profiles,
    )

    summary = summarize(details)
    policy_comparison = compare_policies(details)

    details.to_csv(DETAILS_OUT, index=False)
    summary.to_csv(SUMMARY_OUT, index=False)
    policy_comparison.to_csv(POLICY_OUT, index=False)

    print("=" * 80)
    print("INFILTRATION BEHAVIOR PROFILE STABILITY")
    print("=" * 80)
    print(f"k: {K}")
    print("Profile model: ablation")
    print("Semantic ordering: baseline Flow IAT Min medians")
    print("Cluster IDs: existing aligned IDs; no remapping")
    print("Pattern classification: actual profile medians")
    print("Policy comparison: actual profile medians")
    print(f"Detailed rows: {len(details)}")
    print(f"Features analyzed: {details['feature'].nunique()}")
    print(f"Seeds: {details['sample_seed'].nunique()}")

    print("\nSUMMARY")
    print("-" * 80)

    columns = [
        "feature",
        "dominant_pattern",
        "dominant_pattern_fraction",
        "profile_median_range_median",
        "low_group_zero_fraction_mean",
        "intermediate_group_zero_fraction_mean",
        "high_group_zero_fraction_mean",
    ]

    print(
        summary[columns].to_string(
            index=False,
            float_format=lambda value: f"{value:.4f}",
        )
    )

    print("\nPOLICY SENSITIVITY")
    print("-" * 80)

    difference_columns = [
        column
        for column in policy_comparison.columns
        if column.endswith("_absolute_difference")
    ]

    for column in difference_columns:
        values = policy_comparison[column].dropna()

        if len(values):
            print(
                f"{column}: "
                f"median={values.median():.6g}, "
                f"max={values.max():.6g}"
            )

    print("\nSaved:")
    print(DETAILS_OUT)
    print(SUMMARY_OUT)
    print(POLICY_OUT)


if __name__ == "__main__":
    main()
