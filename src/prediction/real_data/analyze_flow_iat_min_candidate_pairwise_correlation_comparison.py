from __future__ import annotations

import numpy as np
import pandas as pd

from scipy.stats import pearsonr, spearmanr

from analyze_infiltration_fp_common_rows import (
    ASSIGNMENTS_FILE,
    PROFILES_FILE,
    OUTPUT_DIR,
    BASELINE,
    ABLATION,
    OVERLAP_POLICIES,
    get_variant_rows,
    get_usable_features,
)

from analyze_infiltration_fp_clusters import SOURCE_NAME, TARGET_NAME
from evaluate_tcp_sampling_stability import SAMPLE_SEEDS


CANDIDATES = [
    "Bwd Packets/s",
    "Fwd Seg Size Min",
    "Init Bwd Win Bytes",
    "Packet Length Std",
    "Packet Length Variance",
    "Avg Packet Size",
    "Packet Length Max",
    "Packet Length Mean",
    "ECE Flag Count",
    "RST Flag Count",
    "Fwd Packet Length Std",
    "Fwd Packets Length Total",
    "Subflow Fwd Bytes",
    "Fwd Packet Length Max",
    "Flow Bytes/s",
    "Avg Fwd Segment Size",
    "Fwd Packet Length Mean",
    "Fwd Act Data Packets",
    "Bwd Packet Length Max",
    "Bwd Packet Length Std",
]

DETAIL_FILE = (
    OUTPUT_DIR
    / "flow_iat_min_candidate_pairwise_correlation_comparison.csv"
)

SUMMARY_FILE = (
    OUTPUT_DIR
    / "flow_iat_min_candidate_pairwise_correlation_comparison_summary.csv"
)


def correlation_summary(group: pd.DataFrame) -> pd.Series:
    result = {}

    for method, column in [
        ("pearson", "pearson_r"),
        ("spearman", "spearman_rho"),
    ]:
        values = group[column].dropna()

        result[f"{method}_configurations"] = len(values)
        result[f"{method}_min"] = values.min()
        result[f"{method}_median"] = values.median()
        result[f"{method}_max"] = values.max()
        result[f"{method}_std"] = values.std()

        result[f"{method}_positive_fraction"] = (values > 0).mean()
        result[f"{method}_negative_fraction"] = (values < 0).mean()

    result["median_absolute_difference"] = (
        group["pearson_r"] - group["spearman_rho"]
    ).abs().median()

    result["mean_absolute_difference"] = (
        group["pearson_r"] - group["spearman_rho"]
    ).abs().mean()

    return pd.Series(result)


def main():
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    existing_outputs = [
        path for path in (DETAIL_FILE, SUMMARY_FILE)
        if path.exists()
    ]
    if existing_outputs:
        raise FileExistsError(
            "Refusing to overwrite existing output files: "
            + ", ".join(str(path) for path in existing_outputs)
        )

    if not ASSIGNMENTS_FILE.exists():
        raise FileNotFoundError(ASSIGNMENTS_FILE)

    if not PROFILES_FILE.exists():
        raise FileNotFoundError(PROFILES_FILE)

    assignments = pd.read_csv(ASSIGNMENTS_FILE)
    profiles = pd.read_csv(PROFILES_FILE)

    results = []

    for seed in SAMPLE_SEEDS:
        print("\n" + "=" * 75)
        print(f"SEED {seed}")
        print("=" * 75)

        for policy in OVERLAP_POLICIES:
            baseline = get_variant_rows(
                assignments, seed, BASELINE, policy
            )

            ablation = get_variant_rows(
                assignments, seed, ABLATION, policy
            )

            ablation_ids = set(ablation["target_row_id"])

            common_ids = [
                row_id
                for row_id in baseline["target_row_id"]
                if row_id in ablation_ids
            ]

            baseline_features = get_usable_features(
                profiles, seed, BASELINE, policy
            )

            ablation_features = get_usable_features(
                profiles, seed, ABLATION, policy
            )

            available = set(baseline_features) & set(ablation_features)

            candidates = [
                feature
                for feature in CANDIDATES
                if feature in available
            ]

            if len(candidates) != len(CANDIDATES):
                missing = sorted(set(CANDIDATES) - set(candidates))
                raise ValueError(
                    f"Candidate feature mismatch: "
                    f"seed={seed}, policy={policy}, missing={missing}"
                )

            if not common_ids:
                raise ValueError(
                    f"No common target rows: seed={seed}, policy={policy}"
                )

            baseline_common = (
                baseline.set_index("target_row_id").loc[common_ids]
            )

            data = baseline_common[candidates].astype(float)

            if not np.isfinite(data.to_numpy()).all():
                raise ValueError(
                    f"Non-finite values: seed={seed}, policy={policy}"
                )

            constant_features = [
                feature for feature in candidates
                if data[feature].nunique(dropna=False) <= 1
            ]
            if constant_features:
                raise ValueError(
                    f"Constant candidate features on common rows: "
                    f"seed={seed}, policy={policy}, "
                    f"features={constant_features}"
                )

            print(
                f"\nPolicy: {policy}\n"
                f"Common rows: {len(data)}\n"
                f"Candidate features: {len(candidates)}"
            )

            for i, feature_a in enumerate(candidates):
                for feature_b in candidates[i + 1:]:
                    x = data[feature_a].to_numpy()
                    y = data[feature_b].to_numpy()

                    pearson_r, pearson_p = pearsonr(x, y)
                    spearman_rho, spearman_p = spearmanr(x, y)

                    results.append({
                        "source": SOURCE_NAME,
                        "target": TARGET_NAME,
                        "sample_seed": seed,
                        "overlap_policy": policy,
                        "n_common_rows": len(data),
                        "feature_a": feature_a,
                        "feature_b": feature_b,
                        "pearson_r": pearson_r,
                        "pearson_p_value": pearson_p,
                        "spearman_rho": spearman_rho,
                        "spearman_p_value": spearman_p,
                    })

    detail = pd.DataFrame(results)

    expected_rows = (
        len(SAMPLE_SEEDS)
        * len(OVERLAP_POLICIES)
        * (len(CANDIDATES) * (len(CANDIDATES) - 1) // 2)
    )

    if len(detail) != expected_rows:
        raise ValueError(
            f"Unexpected result count: {len(detail)}; "
            f"expected {expected_rows}"
        )

    detail.to_csv(DETAIL_FILE, index=False, mode="x")

    summary = (
        detail.groupby(["feature_a", "feature_b"])
        .apply(correlation_summary, include_groups=False)
        .reset_index()
    )

    summary["abs_spearman_median"] = (
        summary["spearman_median"].abs()
    )

    summary["abs_pearson_median"] = (
        summary["pearson_median"].abs()
    )

    summary = summary.sort_values(
        ["abs_spearman_median", "abs_pearson_median"],
        ascending=False,
    )

    summary.to_csv(SUMMARY_FILE, index=False, mode="x")

    print("\n" + "=" * 75)
    print("TOP PAIRWISE CORRELATION COMPARISONS")
    print("=" * 75)

    display_columns = [
        "feature_a",
        "feature_b",
        "pearson_median",
        "spearman_median",
        "pearson_std",
        "spearman_std",
        "median_absolute_difference",
        "spearman_positive_fraction",
        "spearman_negative_fraction",
    ]

    print(
        summary[display_columns]
        .head(25)
        .to_string(index=False)
    )

    print("\nTotal comparisons:", len(detail))
    print("Unique feature pairs:", len(summary))
    print("Configurations:", detail.groupby(
        ["sample_seed", "overlap_policy"]
    ).ngroups)

    print("\nSaved:")
    print(DETAIL_FILE)
    print(SUMMARY_FILE)


if __name__ == "__main__":
    main()
