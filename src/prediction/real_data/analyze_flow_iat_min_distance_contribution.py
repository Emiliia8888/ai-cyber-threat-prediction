from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.spatial.distance import pdist

from analyze_infiltration_fp_common_rows import (
    OUTPUT_DIR,
    BASELINE,
    ABLATION,
    REMOVED_FEATURE,
    OVERLAP_POLICIES,
    get_variant_rows,
    get_usable_features,
    load_source_scaler,
    ASSIGNMENTS_FILE,
    PROFILES_FILE,
    SOURCE_NAME,
    TARGET_NAME,
)
from analyze_infiltration_fp_clusters import (
    CLUSTER_SCALE_CLIP,
)
from evaluate_tcp_sampling_stability import SAMPLE_SEEDS


OUTPUT_FILE = OUTPUT_DIR / "flow_iat_min_distance_contribution.csv"


def run():
    if OUTPUT_FILE.exists():
        raise FileExistsError(f"Output already exists: {OUTPUT_FILE}")
    for input_file in (ASSIGNMENTS_FILE, PROFILES_FILE):
        if not input_file.is_file():
            raise FileNotFoundError(f"Required input not found: {input_file}")
    assignments = pd.read_csv(ASSIGNMENTS_FILE)
    profiles = pd.read_csv(PROFILES_FILE)

    results = []

    for seed in SAMPLE_SEEDS:
        print(f"\nSEED {seed}")

        source_features, _, scaler = load_source_scaler(seed)
        feature_positions = {
            name: i for i, name in enumerate(source_features)
        }

        for policy in OVERLAP_POLICIES:
            baseline = get_variant_rows(
                assignments, seed, BASELINE, policy
            )
            ablation = get_variant_rows(
                assignments, seed, ABLATION, policy
            )

            ablation_ids = set(ablation["target_row_id"])
            common_ids = baseline.loc[
                baseline["target_row_id"].isin(ablation_ids),
                "target_row_id",
            ].tolist()
            if not common_ids:
                raise RuntimeError(f"No common FP rows: {seed}, {policy}")

            baseline_features = get_usable_features(
                profiles, seed, BASELINE, policy
            )
            ablation_features = get_usable_features(
                profiles, seed, ABLATION, policy
            )

            common_features = [
                f for f in baseline_features
                if f in set(ablation_features)
                and f != REMOVED_FEATURE
            ]

            rows = baseline.set_index("target_row_id").loc[common_ids]
            X_raw = rows[source_features].to_numpy(dtype=float)
            if not np.isfinite(X_raw).all():
                raise ValueError(f"Non-finite source feature values: {seed}, {policy}")
            X_scaled = scaler.transform(X_raw)

            if not common_features:
                raise RuntimeError(f"No common retained features: {seed}, {policy}")
            missing_features = [
                feature for feature in common_features
                if feature not in feature_positions
            ]
            if missing_features:
                raise KeyError(f"Features missing from source scaler: {missing_features}")
            if REMOVED_FEATURE not in feature_positions:
                raise KeyError(f"Removed feature missing from source scaler: {REMOVED_FEATURE}")
            indices = [
                feature_positions[f] for f in common_features
            ] + [feature_positions[REMOVED_FEATURE]]

            X = np.clip(
                X_scaled[:, indices],
                -CLUSTER_SCALE_CLIP,
                CLUSTER_SCALE_CLIP,
            )

            # Last column is Flow IAT Min.
            d_removed = pdist(X[:, [-1]], metric="sqeuclidean")
            d_total = pdist(X, metric="sqeuclidean")

            valid = d_total > 1e-12
            ratios = d_removed[valid] / d_total[valid]

            if len(ratios) == 0:
                raise RuntimeError(
                    f"No non-zero pairwise distances: {seed}, {policy}"
                )

            aggregate_share = (
                d_removed[valid].sum() / d_total[valid].sum()
            )

            results.append({
                "sample_seed": seed,
                "overlap_policy": policy,
                "n_common_fp": len(common_ids),
                "n_common_features": len(common_features),
                "n_pairs": len(ratios),
                "flow_iat_min_aggregate_distance_share": aggregate_share,
                "pair_share_mean": ratios.mean(),
                "pair_share_median": np.median(ratios),
                "pair_share_p90": np.quantile(ratios, 0.90),
                "pair_share_p95": np.quantile(ratios, 0.95),
                "pair_share_max": ratios.max(),
                "pairs_below_1pct": (ratios < 0.01).mean(),
                "pairs_above_5pct": (ratios > 0.05).mean(),
            })

            print(
                f"{policy}: aggregate share="
                f"{aggregate_share:.6%}, "
                f"median pair share={np.median(ratios):.6%}, "
                f"p95={np.quantile(ratios, 0.95):.6%}"
            )

    if not results:
        raise RuntimeError("No distance-contribution results were produced.")
    result_df = pd.DataFrame(results)
    result_df.to_csv(OUTPUT_FILE, index=False, mode="x")

    print("\nSUMMARY")
    print(
        result_df[
            [
                "flow_iat_min_aggregate_distance_share",
                "pair_share_mean",
                "pair_share_median",
                "pair_share_p95",
            ]
        ].describe().to_string()
    )
    print(f"\nSaved: {OUTPUT_FILE}")


if __name__ == "__main__":
    run()
