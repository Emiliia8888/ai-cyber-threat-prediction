from __future__ import annotations

from itertools import combinations

import numpy as np
import pandas as pd

from scipy.spatial.distance import pdist
from scipy.stats import kruskal, mannwhitneyu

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
    get_variant_rows,
    get_usable_features,
    load_source_scaler,
)


# Separate directory: previous results remain untouched.
CONTROL_OUTPUT_DIR = (
    OUTPUT_DIR.parent / "fp_cluster_flow_iat_min_control"
)

DISTANCE_FILE = (
    CONTROL_OUTPUT_DIR / "flow_iat_min_control_distances.csv"
)

TESTS_FILE = (
    CONTROL_OUTPUT_DIR / "flow_iat_min_control_tests.csv"
)

PROFILES_FILE_OUT = (
    CONTROL_OUTPUT_DIR / "flow_iat_min_control_cluster_profiles.csv"
)

POSTHOC_FILE = (
    CONTROL_OUTPUT_DIR / "flow_iat_min_control_posthoc.csv"
)


def holm_adjust(
    p_values: list[float],
) -> np.ndarray:
    """
    Holm-Bonferroni correction.

    Returns adjusted p-values in their original order.
    """

    p_values = np.asarray(p_values, dtype=float)

    if p_values.size == 0:
        return np.array([], dtype=float)

    if not np.isfinite(p_values).all():
        raise ValueError(
            "Non-finite p-values in Holm correction."
        )

    n_tests = len(p_values)

    order = np.argsort(p_values)
    sorted_p = p_values[order]

    adjusted_sorted = np.maximum.accumulate(
        (n_tests - np.arange(n_tests)) * sorted_p
    )

    adjusted_sorted = np.clip(
        adjusted_sorted,
        0.0,
        1.0,
    )

    adjusted = np.empty(n_tests, dtype=float)
    adjusted[order] = adjusted_sorted

    return adjusted


def summarize_pairs(
    d_removed: np.ndarray,
    d_total: np.ndarray,
    d_control: np.ndarray,
    mask: np.ndarray,
) -> dict:

    valid_total = mask & (d_total > 1e-12)
    valid_control = mask & (d_control > 1e-12)

    if not valid_total.any():
        return {
            "n_pairs": 0,
            "aggregate_share": np.nan,
            "median_pair_share": np.nan,
            "p95_pair_share": np.nan,
            "flow_to_control_ratio": np.nan,
            "median_pair_flow_to_control_ratio": np.nan,
            "p95_pair_flow_to_control_ratio": np.nan,
        }

    total_ratios = (
        d_removed[valid_total] / d_total[valid_total]
    )

    if valid_control.any():

        control_ratios = (
            d_removed[valid_control] / d_control[valid_control]
        )

        flow_to_control_ratio = (
            d_removed[valid_control].sum()
            / d_control[valid_control].sum()
        )

        median_control_ratio = float(
            np.median(control_ratios)
        )

        p95_control_ratio = float(
            np.quantile(control_ratios, 0.95)
        )

    else:

        flow_to_control_ratio = np.nan
        median_control_ratio = np.nan
        p95_control_ratio = np.nan

    return {
        "n_pairs": int(valid_total.sum()),

        "aggregate_share": float(
            d_removed[valid_total].sum()
            / d_total[valid_total].sum()
        ),

        "median_pair_share": float(
            np.median(total_ratios)
        ),

        "p95_pair_share": float(
            np.quantile(total_ratios, 0.95)
        ),

        "flow_to_control_ratio": float(
            flow_to_control_ratio
        ),

        "median_pair_flow_to_control_ratio": (
            median_control_ratio
        ),

        "p95_pair_flow_to_control_ratio": (
            p95_control_ratio
        ),
    }


def calculate_kw_effect_size(
    statistic: float,
    n_groups: int,
    n_samples: int,
) -> float:

    denominator = n_samples - n_groups

    if denominator <= 0:
        return np.nan

    return float(
        (statistic - n_groups + 1) / denominator
    )


def benjamini_hochberg(
    p_values: np.ndarray,
) -> np.ndarray:

    p_values = np.asarray(p_values, dtype=float)

    q_values = np.full(len(p_values), np.nan)

    valid_indices = np.flatnonzero(
        np.isfinite(p_values)
    )

    if len(valid_indices) == 0:
        return q_values

    valid_p = p_values[valid_indices]

    order = np.argsort(valid_p)
    sorted_p = valid_p[order]

    m = len(sorted_p)

    adjusted = (
        sorted_p * m / np.arange(1, m + 1)
    )

    adjusted = np.minimum.accumulate(
        adjusted[::-1]
    )[::-1]

    adjusted = np.clip(
        adjusted,
        0.0,
        1.0,
    )

    sorted_q = np.empty(m)
    sorted_q[order] = adjusted

    q_values[valid_indices] = sorted_q

    return q_values


def run_posthoc_tests(
    groups: dict[int, np.ndarray],
    seed: int,
    policy: str,
    k: int,
) -> list[dict]:
    """
    Pairwise two-sided Mann-Whitney U tests.

    Holm correction is applied separately within
    each seed / overlap policy / k combination.
    """

    pair_results = []

    cluster_ids = sorted(groups.keys())

    for cluster_a, cluster_b in combinations(
        cluster_ids,
        2,
    ):

        values_a = groups[cluster_a]
        values_b = groups[cluster_b]

        result = mannwhitneyu(
            values_a,
            values_b,
            alternative="two-sided",
            method="auto",
        )

        u_statistic = float(result.statistic)
        p_value = float(result.pvalue)

        n_a = len(values_a)
        n_b = len(values_b)

        # Positive values indicate that values in
        # cluster_a tend to be greater than cluster_b.
        rank_biserial = (
            2.0 * u_statistic / (n_a * n_b)
        ) - 1.0

        pair_results.append({
            "sample_seed": seed,
            "overlap_policy": policy,
            "k": k,

            "cluster_a": int(cluster_a),
            "cluster_b": int(cluster_b),

            "n_a": int(n_a),
            "n_b": int(n_b),

            "median_a": float(np.median(values_a)),
            "median_b": float(np.median(values_b)),

            "q25_a": float(np.quantile(values_a, 0.25)),
            "q75_a": float(np.quantile(values_a, 0.75)),

            "q25_b": float(np.quantile(values_b, 0.25)),
            "q75_b": float(np.quantile(values_b, 0.75)),

            "mann_whitney_u": u_statistic,
            "p_value": p_value,

            "rank_biserial_a_vs_b": float(
                rank_biserial
            ),
        })

    if not pair_results:
        return []

    adjusted_p_values = holm_adjust(
        [
            result["p_value"]
            for result in pair_results
        ]
    )

    for result, adjusted_p in zip(
        pair_results,
        adjusted_p_values,
    ):

        result["holm_adjusted_p_value"] = float(
            adjusted_p
        )

        result["significant_holm_0_05"] = bool(
            adjusted_p < 0.05
        )

    return pair_results


def run():

    # The new post-hoc output must not already exist.
    # Existing experiment outputs are preserved.
    if POSTHOC_FILE.exists():
        raise FileExistsError(
            "Refusing to overwrite existing post-hoc output: "
            + str(POSTHOC_FILE)
        )

    input_files = (
        ASSIGNMENTS_FILE,
        PROFILES_FILE,
    )

    missing_inputs = [
        path for path in input_files if not path.is_file()
    ]

    if missing_inputs:
        raise FileNotFoundError(
            "Required input files not found: "
            + ", ".join(
                str(path) for path in missing_inputs
            )
        )

    assignments = pd.read_csv(ASSIGNMENTS_FILE)
    profiles = pd.read_csv(PROFILES_FILE)

    distance_results = []
    test_results = []
    cluster_profiles = []
    posthoc_results = []

    for seed in SAMPLE_SEEDS:

        print(f"\n{'=' * 70}")
        print(f"SEED {seed}")
        print("=" * 70)

        source_features, _, scaler = load_source_scaler(seed)

        feature_positions = {
            name: i
            for i, name in enumerate(source_features)
        }

        for policy in OVERLAP_POLICIES:

            print(f"\nPolicy: {policy}")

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

            ablation_ids = set(
                ablation["target_row_id"]
            )

            common_ids = baseline.loc[
                baseline["target_row_id"].isin(ablation_ids),
                "target_row_id",
            ].tolist()

            if len(common_ids) < 20:
                print(
                    f"Skipping: only {len(common_ids)} common FPs"
                )
                continue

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

            ablation_feature_set = set(ablation_features)

            common_features = [
                feature
                for feature in baseline_features
                if feature in ablation_feature_set
                and feature != REMOVED_FEATURE
            ]

            if REMOVED_FEATURE not in baseline_features:
                raise ValueError(
                    f"{REMOVED_FEATURE} is not usable in baseline: "
                    f"seed={seed}, policy={policy}"
                )

            if len(common_features) < 2:
                raise ValueError(
                    f"Not enough common features: "
                    f"seed={seed}, policy={policy}"
                )

            selected_features = (
                common_features + [REMOVED_FEATURE]
            )

            missing_features = [
                feature
                for feature in selected_features
                if feature not in feature_positions
            ]

            if missing_features:
                raise ValueError(
                    "Features missing from source feature list: "
                    + ", ".join(missing_features)
                )

            missing_columns = [
                feature
                for feature in source_features
                if feature not in baseline.columns
            ]

            if missing_columns:
                raise ValueError(
                    "Source features missing from assignments: "
                    + ", ".join(missing_columns)
                )

            rows = (
                baseline
                .set_index("target_row_id")
                .loc[common_ids]
            )

            X_raw = rows[source_features].to_numpy(
                dtype=float
            )

            if not np.isfinite(X_raw).all():
                raise ValueError(
                    f"Non-finite assignment values: "
                    f"seed={seed}, policy={policy}"
                )

            # Reuse the original source-train-fitted scaler.
            X_scaled = scaler.transform(X_raw)

            if not np.isfinite(X_scaled).all():
                raise ValueError(
                    f"Non-finite scaled values: "
                    f"seed={seed}, policy={policy}"
                )

            selected_indices = [
                feature_positions[feature]
                for feature in selected_features
            ]

            X_selected = np.clip(
                X_scaled[:, selected_indices],
                -CLUSTER_SCALE_CLIP,
                CLUSTER_SCALE_CLIP,
            )

            if not np.isfinite(X_selected).all():
                raise ValueError(
                    f"Non-finite selected matrix: "
                    f"seed={seed}, policy={policy}"
                )

            if X_selected.shape[1] < 3:
                raise ValueError(
                    f"Expected at least 3 selected features, "
                    f"got {X_selected.shape[1]}"
                )

            # Last column is Flow IAT Min.
            X_control = X_selected[:, :-1]

            # Scaled and clipped values are used only
            # for the distance calculations.
            flow_iat_min = X_selected[:, -1]

            # Original values are used for statistical
            # tests and descriptive cluster profiles.
            flow_iat_min_raw = rows[
                REMOVED_FEATURE
            ].to_numpy(dtype=float)

            if not np.isfinite(flow_iat_min_raw).all():
                raise ValueError(
                    f"Non-finite raw Flow IAT Min values: "
                    f"seed={seed}, policy={policy}"
                )

            n = len(X_control)

            if n < max(CLUSTER_CANDIDATES):
                print(
                    f"Skipping: only {n} rows; "
                    f"need at least {max(CLUSTER_CANDIDATES)}"
                )
                continue

            # Pairwise indices.
            i, j = np.triu_indices(n, k=1)

            # Full geometry includes Flow IAT Min.
            # Cluster labels will NOT use this full geometry.
            X_full = np.column_stack(
                [X_control, flow_iat_min]
            )

            d_total = pdist(
                X_full,
                metric="sqeuclidean",
            )

            d_removed = pdist(
                flow_iat_min.reshape(-1, 1),
                metric="sqeuclidean",
            )

            d_control = pdist(
                X_control,
                metric="sqeuclidean",
            )

            print(
                f"Common FP: {n}, "
                f"common features: {X_control.shape[1]}"
            )

            for k in CLUSTER_CANDIDATES:

                # Critical control:
                # Flow IAT Min is excluded from clustering.
                model = KMeans(
                    n_clusters=k,
                    random_state=RANDOM_STATE,
                    n_init=20,
                )

                labels = model.fit_predict(X_control)

                unique_labels = np.unique(labels)

                if len(unique_labels) < 2:
                    print(
                        f"k={k}: skipped, fewer than 2 clusters"
                    )
                    continue

                same_cluster = labels[i] == labels[j]
                different_cluster = ~same_cluster

                within = summarize_pairs(
                    d_removed,
                    d_total,
                    d_control,
                    same_cluster,
                )

                between = summarize_pairs(
                    d_removed,
                    d_total,
                    d_control,
                    different_cluster,
                )

                for group_name, metrics in [
                    ("within_cluster", within),
                    ("between_clusters", between),
                ]:

                    distance_results.append({
                        "sample_seed": seed,
                        "overlap_policy": policy,
                        "k": k,
                        "pair_group": group_name,
                        "n_common_fp": n,
                        "n_common_features": X_control.shape[1],
                        **metrics,
                    })

                # Store raw Flow IAT Min values for each
                # independently formed control cluster.
                groups = {}

                for cluster_id in unique_labels:

                    cluster_mask = labels == cluster_id

                    values = flow_iat_min_raw[
                        cluster_mask
                    ]

                    groups[int(cluster_id)] = values

                    cluster_profiles.append({
                        "sample_seed": seed,
                        "overlap_policy": policy,
                        "k": k,
                        "cluster": int(cluster_id),

                        "n_samples": int(len(values)),

                        "cluster_fraction": float(
                            len(values) / n
                        ),

                        "flow_iat_min_raw_mean": float(
                            np.mean(values)
                        ),

                        "flow_iat_min_raw_std": float(
                            np.std(values)
                        ),

                        "flow_iat_min_raw_median": float(
                            np.median(values)
                        ),

                        "flow_iat_min_raw_q25": float(
                            np.quantile(values, 0.25)
                        ),

                        "flow_iat_min_raw_q75": float(
                            np.quantile(values, 0.75)
                        ),
                    })

                # Kruskal-Wallis omnibus test.
                try:

                    kw_result = kruskal(
                        *groups.values()
                    )

                    statistic = float(
                        kw_result.statistic
                    )

                    p_value = float(
                        kw_result.pvalue
                    )

                    effect_size = calculate_kw_effect_size(
                        statistic,
                        len(groups),
                        n,
                    )

                except ValueError:

                    statistic = np.nan
                    p_value = np.nan
                    effect_size = np.nan

                test_results.append({
                    "sample_seed": seed,
                    "overlap_policy": policy,
                    "k": k,
                    "n_common_fp": n,
                    "n_common_features": X_control.shape[1],
                    "n_clusters": len(unique_labels),
                    "kruskal_statistic": statistic,
                    "kruskal_p_value": p_value,
                    "kruskal_epsilon_squared": effect_size,
                })

                # Pairwise post-hoc comparisons.
                current_posthoc = run_posthoc_tests(
                    groups,
                    seed,
                    policy,
                    k,
                )

                posthoc_results.extend(
                    current_posthoc
                )

                print(
                    f"k={k}: "
                    f"within share={within['aggregate_share']:.4%}, "
                    f"between share={between['aggregate_share']:.4%}, "
                    f"within Flow/control="
                    f"{within['flow_to_control_ratio']:.4f}, "
                    f"between Flow/control="
                    f"{between['flow_to_control_ratio']:.4f}, "
                    f"KW p={p_value:.4g}, "
                    f"epsilon²={effect_size:.4f}, "
                    f"post-hoc pairs={len(current_posthoc)}"
                )

    if not distance_results:
        raise RuntimeError(
            "No valid control distance results were produced."
        )

    if not test_results:
        raise RuntimeError(
            "No valid Kruskal-Wallis results were produced."
        )

    if not posthoc_results:
        raise RuntimeError(
            "No valid post-hoc results were produced."
        )

    distance_df = pd.DataFrame(distance_results)
    tests_df = pd.DataFrame(test_results)
    profiles_df = pd.DataFrame(cluster_profiles)
    posthoc_df = pd.DataFrame(posthoc_results)

    # Correct all Kruskal-Wallis tests across seeds,
    # overlap policies and k values.
    tests_df["kruskal_fdr_q_value"] = benjamini_hochberg(
        tests_df["kruskal_p_value"].to_numpy()
    )

    distance_summary = (
        distance_df
        .groupby(["k", "pair_group"])
        .agg(
            n_runs=("aggregate_share", "count"),

            aggregate_share_mean=(
                "aggregate_share",
                "mean",
            ),

            aggregate_share_std=(
                "aggregate_share",
                "std",
            ),

            median_pair_share_mean=(
                "median_pair_share",
                "mean",
            ),

            p95_pair_share_mean=(
                "p95_pair_share",
                "mean",
            ),

            flow_to_control_ratio_mean=(
                "flow_to_control_ratio",
                "mean",
            ),

            flow_to_control_ratio_std=(
                "flow_to_control_ratio",
                "std",
            ),
        )
        .reset_index()
    )

    # Create the directory only after all calculations succeed.
    CONTROL_OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    # Preserve existing experiment outputs.
    # Only create these files if they do not already exist.
    legacy_outputs = [
        (DISTANCE_FILE, distance_df),
        (TESTS_FILE, tests_df),
        (PROFILES_FILE_OUT, profiles_df),
    ]

    for path, dataframe in legacy_outputs:

        if path.exists():

            print(
                f"Preserving existing output: {path}"
            )

        else:

            dataframe.to_csv(
                path,
                index=False,
                mode="x",
            )

            print(
                f"Created output: {path}"
            )

    # The new post-hoc output must never overwrite an existing file.
    posthoc_df.to_csv(
        POSTHOC_FILE,
        index=False,
        mode="x",
    )

    print("\n" + "=" * 70)
    print("FLOW IAT MIN CONTROL EXPERIMENT COMPLETED")
    print("=" * 70)

    print("\nDISTANCE SUMMARY")
    print(
        distance_summary.to_string(index=False)
    )

    print("\nKRUSKAL-WALLIS RESULTS")

    print(
        tests_df[
            [
                "sample_seed",
                "overlap_policy",
                "k",
                "kruskal_p_value",
                "kruskal_fdr_q_value",
                "kruskal_epsilon_squared",
            ]
        ].to_string(index=False)
    )

    print("\nPOST-HOC RESULTS")

    print(
        posthoc_df[
            [
                "sample_seed",
                "overlap_policy",
                "k",
                "cluster_a",
                "cluster_b",
                "p_value",
                "holm_adjusted_p_value",
                "significant_holm_0_05",
            ]
        ].to_string(index=False)
    )

    print("\nOUTPUT FILES")
    print(DISTANCE_FILE)
    print(TESTS_FILE)
    print(PROFILES_FILE_OUT)
    print(POSTHOC_FILE)


if __name__ == "__main__":
    run()
