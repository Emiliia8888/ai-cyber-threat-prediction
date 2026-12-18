from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.spatial.distance import pdist

from sklearn.cluster import KMeans

from evaluate_tcp_sampling_stability import SAMPLE_SEEDS
from analyze_infiltration_fp_clusters import (
    CLUSTER_CANDIDATES,
    CLUSTER_SCALE_CLIP,
    RANDOM_STATE,
)
from analyze_infiltration_fp_common_rows import (
    OUTPUT_DIR,
    ASSIGNMENTS_FILE,
    PROFILES_FILE,
    BASELINE,
    ABLATION,
    REMOVED_FEATURE,
    OVERLAP_POLICIES,
    SOURCE_NAME,
    TARGET_NAME,
    get_variant_rows,
    get_usable_features,
    load_source_scaler,
)


OUTPUT_FILE = OUTPUT_DIR / "flow_iat_min_within_between.csv"


def summarize_pairs(
    d_removed: np.ndarray,
    d_total: np.ndarray,
    mask: np.ndarray,
) -> dict:
    valid = mask & (d_total > 1e-12)

    if not valid.any():
        return {
            "n_pairs": 0,
            "aggregate_share": np.nan,
            "median_pair_share": np.nan,
            "p95_pair_share": np.nan,
        }

    ratios = d_removed[valid] / d_total[valid]

    return {
        "n_pairs": int(valid.sum()),
        "aggregate_share": (
            d_removed[valid].sum() / d_total[valid].sum()
        ),
        "median_pair_share": float(np.median(ratios)),
        "p95_pair_share": float(np.quantile(ratios, 0.95)),
    }


def run():
    summary_file = OUTPUT_DIR / "flow_iat_min_within_between_summary.csv"
    output_files = (OUTPUT_FILE, summary_file)
    existing_outputs = [path for path in output_files if path.exists()]
    if existing_outputs:
        raise FileExistsError(
            "Refusing to overwrite existing outputs: "
            + ", ".join(str(path) for path in existing_outputs)
        )
    input_files = (ASSIGNMENTS_FILE, PROFILES_FILE)
    missing_inputs = [path for path in input_files if not path.is_file()]
    if missing_inputs:
        raise FileNotFoundError(
            "Required input files not found: "
            + ", ".join(str(path) for path in missing_inputs)
        )
    assignments = pd.read_csv(ASSIGNMENTS_FILE)
    profiles = pd.read_csv(PROFILES_FILE)

    results = []

    for seed in SAMPLE_SEEDS:
        print(f"\n{'=' * 70}\nSEED {seed}\n{'=' * 70}")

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

            if len(common_ids) < 20:
                print(f"Skipping: only {len(common_ids)} common FPs")
                continue
            if REMOVED_FEATURE not in baseline_features:
                raise ValueError(
                    f"{REMOVED_FEATURE} is not usable in baseline "
                    f"for seed={seed}, policy={policy}"
                )
            if len(common_features) < 2:
                raise ValueError(
                    f"Not enough common features: seed={seed}, "
                    f"policy={policy}"
                )
            missing_features = [
                name for name in common_features + [REMOVED_FEATURE]
                if name not in feature_positions
            ]
            if missing_features:
                raise ValueError(
                    "Features missing from source feature list: "
                    + ", ".join(missing_features)
                )
            missing_columns = [
                name for name in source_features
                if name not in baseline.columns
            ]
            if missing_columns:
                raise ValueError(
                    "Source features missing from assignments: "
                    + ", ".join(missing_columns)
                )
            rows = baseline.set_index("target_row_id").loc[common_ids]
            X_raw = rows[source_features].to_numpy(dtype=float)
            if not np.isfinite(X_raw).all():
                raise ValueError(
                    f"Non-finite assignment values for seed={seed}, "
                    f"policy={policy}"
                )
            X_scaled = scaler.transform(X_raw)
            if not np.isfinite(X_scaled).all():
                raise ValueError(
                    f"Non-finite scaled values for seed={seed}, "
                    f"policy={policy}"
                )

            feature_names = common_features + [REMOVED_FEATURE]
            indices = [feature_positions[f] for f in feature_names]

            X = np.clip(
                X_scaled[:, indices],
                -CLUSTER_SCALE_CLIP,
                CLUSTER_SCALE_CLIP,
            )

            if X.shape[1] < 3:
                raise ValueError(
                    f"Expected at least 3 selected features, got {X.shape[1]} "
                    f"for seed={seed}, policy={policy}"
                )
            if not np.isfinite(X).all():
                raise ValueError(
                    f"Non-finite clustering matrix for seed={seed}, "
                    f"policy={policy}"
                )
            if len(X) < max(CLUSTER_CANDIDATES):
                print(
                    f"Skipping: only {len(X)} common FPs; "
                    f"need at least {max(CLUSTER_CANDIDATES)}"
                )
                continue

            # Same feature order and KMeans settings as the
            # controlled common-rows experiment.
            n = len(X)
            i, j = np.triu_indices(n, k=1)

            d_total = pdist(X, metric="sqeuclidean")
            d_removed = pdist(X[:, [-1]], metric="sqeuclidean")

            print(f"\nPolicy: {policy}, common FP: {n}")

            for k in CLUSTER_CANDIDATES:
                model = KMeans(
                    n_clusters=k,
                    random_state=RANDOM_STATE,
                    n_init=20,
                )
                labels = model.fit_predict(X)

                same_cluster = labels[i] == labels[j]
                different_cluster = ~same_cluster

                within = summarize_pairs(
                    d_removed, d_total, same_cluster
                )
                between = summarize_pairs(
                    d_removed, d_total, different_cluster
                )

                for group_name, metrics in [
                    ("within_cluster", within),
                    ("between_clusters", between),
                ]:
                    results.append({
                        "sample_seed": seed,
                        "overlap_policy": policy,
                        "k": k,
                        "pair_group": group_name,
                        **metrics,
                    })

                print(
                    f"k={k}: "
                    f"within share={within['aggregate_share']:.4%} "
                    f"({within['n_pairs']} pairs), "
                    f"between share={between['aggregate_share']:.4%} "
                    f"({between['n_pairs']} pairs)"
                )

    if not results:
        raise ValueError("No within/between distance results were produced.")
    result_df = pd.DataFrame(results)
    result_df.to_csv(OUTPUT_FILE, index=False, mode="x")

    summary = (
        result_df.groupby(["k", "pair_group"])
        .agg(
            n_runs=("aggregate_share", "count"),
            aggregate_share_mean=("aggregate_share", "mean"),
            aggregate_share_std=("aggregate_share", "std"),
            median_pair_share_mean=("median_pair_share", "mean"),
            p95_pair_share_mean=("p95_pair_share", "mean"),
        )
        .reset_index()
    )

    summary.to_csv(summary_file, index=False, mode="x")

    print("\nSUMMARY")
    print(summary.to_string(index=False))
    print(f"\nDetailed results: {OUTPUT_FILE}")
    print(f"Summary: {summary_file}")


if __name__ == "__main__":
    run()
