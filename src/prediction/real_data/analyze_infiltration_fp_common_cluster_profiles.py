from __future__ import annotations

import numpy as np
import pandas as pd

from scipy.optimize import linear_sum_assignment
from sklearn.cluster import KMeans
from sklearn.metrics import adjusted_rand_score

from evaluate_tcp_sampling_stability import SAMPLE_SEEDS

from analyze_infiltration_fp_clusters import (
    RANDOM_STATE,
    CLUSTER_CANDIDATES,
    CLUSTER_SCALE_CLIP,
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


PROFILES_OUTPUT = OUTPUT_DIR / "common_row_cluster_profiles.csv"
COMPARISON_OUTPUT = OUTPUT_DIR / "common_row_cluster_profile_comparison.csv"
MAPPING_OUTPUT = OUTPUT_DIR / "common_row_cluster_label_mapping.csv"


def calculate_profile(
    values: pd.Series,
) -> dict:
    values = values.dropna()

    return {
        "n": len(values),
        "zero_fraction": float((values == 0).mean()) if len(values) else np.nan,
        "mean": float(values.mean()) if len(values) else np.nan,
        "median": float(values.median()) if len(values) else np.nan,
        "std": float(values.std()) if len(values) > 1 else np.nan,
        "p25": float(values.quantile(0.25)) if len(values) else np.nan,
        "p75": float(values.quantile(0.75)) if len(values) else np.nan,
        "p90": float(values.quantile(0.90)) if len(values) else np.nan,
        "p95": float(values.quantile(0.95)) if len(values) else np.nan,
    }


def match_cluster_labels(
    baseline_labels: np.ndarray,
    ablation_labels: np.ndarray,
    k: int,
) -> tuple[dict, float]:
    contingency = np.zeros((k, k), dtype=int)

    for baseline_label, ablation_label in zip(
        baseline_labels, ablation_labels
    ):
        contingency[baseline_label, ablation_label] += 1

    baseline_indices, ablation_indices = linear_sum_assignment(
        -contingency
    )

    mapping = {
        int(ablation_label): int(baseline_label)
        for baseline_label, ablation_label
        in zip(baseline_indices, ablation_indices)
    }

    matched = np.array([
        mapping[int(label)] for label in ablation_labels
    ])

    agreement = float(np.mean(baseline_labels == matched))
    return mapping, agreement


def run():
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    assignments = pd.read_csv(ASSIGNMENTS_FILE)
    profiles = pd.read_csv(PROFILES_FILE)

    profile_rows = []
    comparison_rows = []
    mapping_rows = []

    for seed in SAMPLE_SEEDS:
        print(f"\n{'=' * 75}\nSEED {seed}\n{'=' * 75}")

        source_features, _, scaler = load_source_scaler(seed)

        feature_positions = {
            name: index
            for index, name in enumerate(source_features)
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
                feature
                for feature in baseline_features
                if feature in set(ablation_features)
                and feature != REMOVED_FEATURE
            ]

            if REMOVED_FEATURE not in baseline_features:
                raise ValueError(
                    f"{REMOVED_FEATURE} missing from baseline: "
                    f"seed={seed}, policy={policy}"
                )

            rows = (
                baseline.set_index("target_row_id")
                .loc[common_ids]
            )

            X_raw = rows[source_features].to_numpy(dtype=float)

            if not np.isfinite(X_raw).all():
                raise ValueError(
                    f"Non-finite values: seed={seed}, policy={policy}"
                )

            X_scaled = scaler.transform(X_raw)

            baseline_names = common_features + [REMOVED_FEATURE]

            baseline_indices = [
                feature_positions[name] for name in baseline_names
            ]

            ablation_indices = [
                feature_positions[name] for name in common_features
            ]

            X_baseline = np.clip(
                X_scaled[:, baseline_indices],
                -CLUSTER_SCALE_CLIP,
                CLUSTER_SCALE_CLIP,
            )

            X_ablation = np.clip(
                X_scaled[:, ablation_indices],
                -CLUSTER_SCALE_CLIP,
                CLUSTER_SCALE_CLIP,
            )

            raw_common = rows[common_features].reset_index(drop=True)
            raw_removed = rows[REMOVED_FEATURE].reset_index(drop=True)

            print(
                f"\nPolicy: {policy}, "
                f"common FP rows: {len(common_ids)}"
            )

            for k in CLUSTER_CANDIDATES:
                model_baseline = KMeans(
                    n_clusters=k,
                    random_state=RANDOM_STATE,
                    n_init=20,
                )

                model_ablation = KMeans(
                    n_clusters=k,
                    random_state=RANDOM_STATE,
                    n_init=20,
                )

                labels_baseline = model_baseline.fit_predict(X_baseline)
                labels_ablation = model_ablation.fit_predict(X_ablation)

                ari = adjusted_rand_score(
                    labels_baseline, labels_ablation
                )

                mapping, agreement = match_cluster_labels(
                    labels_baseline, labels_ablation, k
                )

                labels_ablation_matched = np.array([
                    mapping[int(label)] for label in labels_ablation
                ])

                if ari < 0.999999:
                    print(
                        f"WARNING: ARI={ari:.6f} for "
                        f"seed={seed}, policy={policy}, k={k}"
                    )

                for ablation_cluster, baseline_cluster in mapping.items():
                    mapping_rows.append({
                        "sample_seed": seed,
                        "overlap_policy": policy,
                        "k": k,
                        "baseline_cluster": baseline_cluster,
                        "ablation_original_cluster": ablation_cluster,
                        "n_matched_rows": int(
                            np.sum(
                                (labels_baseline == baseline_cluster)
                                & (labels_ablation == ablation_cluster)
                            )
                        ),
                        "ari": ari,
                        "row_label_agreement": agreement,
                    })

                for model_name, labels, features in [
                    (
                        "baseline",
                        labels_baseline,
                        common_features + [REMOVED_FEATURE],
                    ),
                    (
                        "ablation",
                        labels_ablation_matched,
                        common_features,
                    ),
                ]:
                    for cluster in range(k):
                        mask = labels == cluster
                        cluster_n = int(mask.sum())

                        for feature in features:
                            if feature == REMOVED_FEATURE:
                                values = raw_removed.loc[mask]
                            else:
                                values = raw_common[feature].loc[mask]

                            stats = calculate_profile(values)

                            profile_rows.append({
                                "source": SOURCE_NAME,
                                "target": TARGET_NAME,
                                "sample_seed": seed,
                                "overlap_policy": policy,
                                "k": k,
                                "model": model_name,
                                "cluster": cluster,
                                "feature": feature,
                                "cluster_n": cluster_n,
                                **stats,
                            })

                baseline_profile = pd.DataFrame([
                    {
                        "cluster": cluster,
                        "feature": feature,
                        **calculate_profile(
                            raw_common[feature].loc[
                                labels_baseline == cluster
                            ]
                        ),
                    }
                    for cluster in range(k)
                    for feature in common_features
                ])

                ablation_profile = pd.DataFrame([
                    {
                        "cluster": cluster,
                        "feature": feature,
                        **calculate_profile(
                            raw_common[feature].loc[
                                labels_ablation_matched == cluster
                            ]
                        ),
                    }
                    for cluster in range(k)
                    for feature in common_features
                ])

                merged = baseline_profile.merge(
                    ablation_profile,
                    on=["cluster", "feature"],
                    suffixes=("_baseline", "_ablation"),
                    validate="one_to_one",
                )

                for _, row in merged.iterrows():
                    comparison_rows.append({
                        "sample_seed": seed,
                        "overlap_policy": policy,
                        "k": k,
                        "cluster": int(row["cluster"]),
                        "feature": row["feature"],
                        "baseline_mean": row["mean_baseline"],
                        "ablation_mean": row["mean_ablation"],
                        "mean_difference": (
                            row["mean_ablation"] - row["mean_baseline"]
                        ),
                        "baseline_median": row["median_baseline"],
                        "ablation_median": row["median_ablation"],
                        "median_difference": (
                            row["median_ablation"]
                            - row["median_baseline"]
                        ),
                    })

                print(
                    f"k={k}: ARI={ari:.4f}, "
                    f"matched row agreement={agreement:.4%}, "
                    f"cluster sizes="
                    f"{np.bincount(labels_baseline, minlength=k).tolist()}"
                )

    profiles_df = pd.DataFrame(profile_rows)
    comparison_df = pd.DataFrame(comparison_rows)
    mapping_df = pd.DataFrame(mapping_rows)

    profiles_df.to_csv(PROFILES_OUTPUT, index=False)
    comparison_df.to_csv(COMPARISON_OUTPUT, index=False)
    mapping_df.to_csv(MAPPING_OUTPUT, index=False)

    print("\n" + "=" * 75)
    print("COMMON-ROW CLUSTER PROFILE ANALYSIS COMPLETED")
    print("=" * 75)

    print("\nCluster label mapping:")
    print(mapping_df.head(20).to_string(index=False))

    print("\nFlow IAT Min profiles:")
    flow_profiles = profiles_df.loc[
        profiles_df["feature"] == REMOVED_FEATURE,
        [
            "sample_seed",
            "overlap_policy",
            "k",
            "cluster",
            "cluster_n",
            "mean",
            "median",
            "std",
            "p25",
            "p75",
        ],
    ]
    print(flow_profiles.to_string(index=False))

    print("\nCommon-feature profile differences:")
    print(
        comparison_df[
            ["mean_difference", "median_difference"]
        ].abs().describe().to_string()
    )

    print(f"\nProfiles: {PROFILES_OUTPUT}")
    print(f"Comparison: {COMPARISON_OUTPUT}")
    print(f"Label mapping: {MAPPING_OUTPUT}")


if __name__ == "__main__":
    run()
