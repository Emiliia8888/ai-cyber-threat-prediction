
from __future__ import annotations

import numpy as np
import pandas as pd

from scipy.stats import kruskal
from sklearn.cluster import KMeans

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
    get_variant_rows,
    get_usable_features,
    load_source_scaler,
)


OUTPUT_FILE = OUTPUT_DIR / "flow_iat_min_cluster_association.csv"
SUMMARY_FILE = OUTPUT_DIR / "flow_iat_min_cluster_association_summary.csv"


def epsilon_squared(h_stat: float, n: int, k: int) -> float:
    if n <= k:
        return np.nan

    return float(max(0.0, (h_stat - k + 1) / (n - k)))


def benjamini_hochberg(p_values: np.ndarray) -> np.ndarray:
    """
    Benjamini-Hochberg FDR correction.

    Returns adjusted p-values in the original input order.
    """
    p_values = np.asarray(p_values, dtype=float)

    if p_values.ndim != 1:
        raise ValueError("p_values must be a one-dimensional array")

    if not np.isfinite(p_values).all():
        raise ValueError("p_values contain non-finite values")

    if ((p_values < 0) | (p_values > 1)).any():
        raise ValueError("p_values must be between 0 and 1")

    n = len(p_values)

    if n == 0:
        return np.array([], dtype=float)

    order = np.argsort(p_values)
    sorted_p = p_values[order]

    ranks = np.arange(1, n + 1, dtype=float)

    adjusted_sorted = sorted_p * n / ranks

    # Enforce monotonicity of adjusted p-values.
    adjusted_sorted = np.minimum.accumulate(
        adjusted_sorted[::-1]
    )[::-1]

    adjusted_sorted = np.clip(adjusted_sorted, 0.0, 1.0)

    adjusted = np.empty(n, dtype=float)
    adjusted[order] = adjusted_sorted

    return adjusted


def run():
    assignments = pd.read_csv(ASSIGNMENTS_FILE)
    profiles = pd.read_csv(PROFILES_FILE)

    results = []

    for seed in SAMPLE_SEEDS:
        print(f"\n{'=' * 70}")
        print(f"SEED {seed}")
        print("=" * 70)

        source_features, _, scaler = load_source_scaler(seed)

        feature_positions = {
            name: i for i, name in enumerate(source_features)
        }

        for policy in OVERLAP_POLICIES:
            baseline = get_variant_rows(
                assignments,
                seed,
                BASELINE,
                policy,
            )

            ablation = get_variant_rows(
                assignments,
                seed,
                ABLATION,
                policy,
            )

            ablation_ids = set(ablation["target_row_id"])

            common_ids = baseline.loc[
                baseline["target_row_id"].isin(ablation_ids),
                "target_row_id",
            ].tolist()

            baseline_features = get_usable_features(
                profiles,
                seed,
                BASELINE,
                policy,
            )

            ablation_features = get_usable_features(
                profiles,
                seed,
                ABLATION,
                policy,
            )

            common_features = [
                feature
                for feature in baseline_features
                if feature in set(ablation_features)
                and feature != REMOVED_FEATURE
            ]

            if REMOVED_FEATURE not in baseline_features:
                raise ValueError(
                    f"{REMOVED_FEATURE} missing from baseline features"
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

            ablation_indices = [
                feature_positions[feature]
                for feature in common_features
            ]

            X_ablation = np.clip(
                X_scaled[:, ablation_indices],
                -CLUSTER_SCALE_CLIP,
                CLUSTER_SCALE_CLIP,
            )

            flow_values = (
                rows[REMOVED_FEATURE]
                .reset_index(drop=True)
                .to_numpy(dtype=float)
            )

            print(
                f"\nPolicy: {policy}, "
                f"common FP rows: {len(common_ids)}"
            )

            for k in CLUSTER_CANDIDATES:
                model = KMeans(
                    n_clusters=k,
                    random_state=RANDOM_STATE,
                    n_init=20,
                )

                # Clusters are formed WITHOUT Flow IAT Min.
                labels = model.fit_predict(X_ablation)

                # Test whether Flow IAT Min differs across those clusters.
                groups = [
                    flow_values[labels == cluster]
                    for cluster in range(k)
                ]

                if any(len(group) == 0 for group in groups):
                    raise ValueError(
                        f"Empty cluster: seed={seed}, "
                        f"policy={policy}, k={k}"
                    )

                h_stat, p_value = kruskal(*groups)

                n = len(flow_values)
                effect = epsilon_squared(h_stat, n, k)

                results.append({
                    "sample_seed": seed,
                    "overlap_policy": policy,
                    "k": k,
                    "n": n,
                    "kruskal_h": float(h_stat),
                    "p_value": float(p_value),
                    "epsilon_squared": effect,
                    "cluster_sizes": ";".join(
                        str(len(group)) for group in groups
                    ),
                    "cluster_medians": ";".join(
                        f"{np.median(group):.4f}"
                        for group in groups
                    ),
                })

                print(
                    f"k={k}: H={h_stat:.4f}, "
                    f"p={p_value:.4e}, "
                    f"epsilon²={effect:.4f}"
                )

    results_df = pd.DataFrame(results)

    # Apply Benjamini-Hochberg correction to all 40 tests.
    results_df["p_value_fdr"] = benjamini_hochberg(
        results_df["p_value"].to_numpy()
    )

    results_df["significant_fdr_0_05"] = (
        results_df["p_value_fdr"] < 0.05
    )

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    results_df.to_csv(OUTPUT_FILE, index=False)

    summary = (
        results_df.groupby(["k", "overlap_policy"])
        .agg(
            n_tests=("p_value", "count"),
            median_epsilon_squared=("epsilon_squared", "median"),
            mean_epsilon_squared=("epsilon_squared", "mean"),
            min_epsilon_squared=("epsilon_squared", "min"),
            max_epsilon_squared=("epsilon_squared", "max"),
            significant_tests=("significant_fdr_0_05", "sum"),
            median_fdr_p=("p_value_fdr", "median"),
        )
        .reset_index()
    )

    summary.to_csv(SUMMARY_FILE, index=False)

    print("\n" + "=" * 70)
    print("FLOW IAT MIN CLUSTER ASSOCIATION COMPLETED")
    print("=" * 70)

    print("\nSummary:")
    print(summary.to_string(index=False))

    print(f"\nDetailed results: {OUTPUT_FILE}")
    print(f"Summary: {SUMMARY_FILE}")


if __name__ == "__main__":
    run()
