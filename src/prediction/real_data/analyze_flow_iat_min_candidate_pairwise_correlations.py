from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

from analyze_infiltration_fp_common_rows import (
    ASSIGNMENTS_FILE,
    PROFILES_FILE,
    OUTPUT_DIR,
    BASELINE,
    ABLATION,
    REMOVED_FEATURE,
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

DETAIL_FILE = OUTPUT_DIR / "flow_iat_min_candidate_pairwise_correlations.csv"
SUMMARY_FILE = OUTPUT_DIR / "flow_iat_min_candidate_pairwise_correlations_summary.csv"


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
            candidates = [f for f in CANDIDATES if f in available]

            if len(candidates) < 2:
                raise ValueError(
                    f"Not enough candidate features: seed={seed}, policy={policy}"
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
                    rho, p_value = spearmanr(
                        data[feature_a],
                        data[feature_b],
                    )

                    results.append({
                        "source": SOURCE_NAME,
                        "target": TARGET_NAME,
                        "sample_seed": seed,
                        "overlap_policy": policy,
                        "n_common_rows": len(data),
                        "feature_a": feature_a,
                        "feature_b": feature_b,
                        "spearman_rho": rho,
                        "p_value": p_value,
                    })

    detail = pd.DataFrame(results)
    detail.to_csv(DETAIL_FILE, index=False, mode="x")

    summary = (
        detail.groupby(["feature_a", "feature_b"])
        .agg(
            configurations=("spearman_rho", "count"),
            rho_min=("spearman_rho", "min"),
            rho_median=("spearman_rho", "median"),
            rho_max=("spearman_rho", "max"),
            rho_std=("spearman_rho", "std"),
            positive_fraction=(
                "spearman_rho", lambda x: (x > 0).mean()
            ),
            negative_fraction=(
                "spearman_rho", lambda x: (x < 0).mean()
            ),
        )
        .reset_index()
    )

    summary["abs_rho_median"] = summary["rho_median"].abs()
    summary = summary.sort_values(
        "abs_rho_median", ascending=False
    )
    summary.to_csv(SUMMARY_FILE, index=False, mode="x")

    print("\n" + "=" * 75)
    print("TOP PAIRWISE CORRELATIONS")
    print("=" * 75)
    print(summary.head(20).to_string(index=False))

    print("\nSaved:")
    print(DETAIL_FILE)
    print(SUMMARY_FILE)


if __name__ == "__main__":
    main()
