from __future__ import annotations

from itertools import combinations

import numpy as np
import pandas as pd

from scipy.spatial.distance import pdist
from scipy.stats import kruskal, mannwhitneyu

from sklearn.cluster import KMeans
from sklearn.metrics import adjusted_rand_score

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


# Separate output directory for direction-control experiments.
CONTROL_OUTPUT_DIR = (
    OUTPUT_DIR.parent / "fp_cluster_flow_iat_direction_control"
)

DISTANCE_FILE = (
    CONTROL_OUTPUT_DIR / "flow_iat_direction_control_distances.csv"
)

TESTS_FILE = (
    CONTROL_OUTPUT_DIR / "flow_iat_direction_control_tests.csv"
)

PROFILES_FILE_OUT = (
    CONTROL_OUTPUT_DIR / "flow_iat_direction_control_cluster_profiles.csv"
)

POSTHOC_FILE = (
    CONTROL_OUTPUT_DIR / "flow_iat_direction_control_posthoc.csv"
)

LABELS_FILE = (
    CONTROL_OUTPUT_DIR / "flow_iat_direction_control_labels.csv"
)

ARI_FILE = (
    CONTROL_OUTPUT_DIR / "flow_iat_direction_control_ari.csv"
)


# Features excluded from direction-control clustering.
DIRECTION_FEATURES = {
    "Total Fwd Packets",
    "Total Backward Packets",
    "Fwd Packets Length Total",
    "Bwd Packets Length Total",
    "Fwd Packet Length Max",
    "Fwd Packet Length Mean",
    "Fwd Packet Length Std",
    "Bwd Packet Length Max",
    "Bwd Packet Length Mean",
    "Bwd Packet Length Std",
    "Fwd PSH Flags",
    "Fwd URG Flags",
    "Fwd Header Length",
    "Bwd Header Length",
    "Fwd Packets/s",
    "Bwd Packets/s",
    "Down/Up Ratio",
    "Avg Fwd Segment Size",
    "Avg Bwd Segment Size",
    "Subflow Fwd Packets",
    "Subflow Fwd Bytes",
    "Subflow Bwd Packets",
    "Subflow Bwd Bytes",
    "Init Fwd Win Bytes",
    "Init Bwd Win Bytes",
    "Fwd Act Data Packets",
    "Fwd Seg Size Min",
}

OTHER_IAT_FEATURES = {
    "Flow IAT Mean",
    "Flow IAT Std",
    "Flow IAT Max",
    "Fwd IAT Total",
    "Fwd IAT Mean",
    "Fwd IAT Std",
    "Fwd IAT Max",
    "Fwd IAT Min",
    "Bwd IAT Total",
    "Bwd IAT Mean",
    "Bwd IAT Std",
    "Bwd IAT Max",
    "Bwd IAT Min",
}

EXPERIMENT_VARIANTS = {
    "B_no_direction": DIRECTION_FEATURES,
    "C_no_direction_no_other_iat": (
        DIRECTION_FEATURES | OTHER_IAT_FEATURES
    ),
}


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
    Holm correction is applied later across both experiment variants
    within each seed / overlap policy / k family.
    """
    pair_results = []
    cluster_ids = sorted(groups.keys())

    for cluster_a, cluster_b in combinations(cluster_ids, 2):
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
            "rank_biserial_a_vs_b": float(rank_biserial),
        })

    return pair_results


def run():
    if any(path.exists() for path in (
        DISTANCE_FILE,
        TESTS_FILE,
        PROFILES_FILE_OUT,
        POSTHOC_FILE,
        LABELS_FILE,
        ARI_FILE,
    )):
        raise FileExistsError(
            "Direction-control output already exists. "
            "Refusing to overwrite."
        )

    input_files = (ASSIGNMENTS_FILE, PROFILES_FILE)
    missing = [path for path in input_files if not path.is_file()]
    if missing:
        raise FileNotFoundError(
            "Required input files not found: "
            + ", ".join(str(path) for path in missing)
        )

    assignments = pd.read_csv(ASSIGNMENTS_FILE)
    profiles = pd.read_csv(PROFILES_FILE)

    distance_results = []
    test_results = []
    cluster_profiles = []
    posthoc_results = []
    cluster_labels = []

    for seed in SAMPLE_SEEDS:
        print(f"\\n{'=' * 70}\\nSEED {seed}\\n{'=' * 70}")
        source_features, _, scaler = load_source_scaler(seed)
        feature_positions = {
            name: i for i, name in enumerate(source_features)
        }

        for policy in OVERLAP_POLICIES:
            print(f"\\nPolicy: {policy}")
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

            if len(common_ids) < 20:
                print(f"Skipping: only {len(common_ids)} common FPs")
                continue

            baseline_features = get_usable_features(
                profiles, seed, BASELINE, policy
            )
            ablation_features = get_usable_features(
                profiles, seed, ABLATION, policy
            )
            ablation_set = set(ablation_features)
            common_features = [
                f for f in baseline_features
                if f in ablation_set and f != REMOVED_FEATURE
            ]

            if REMOVED_FEATURE not in baseline_features:
                raise ValueError(
                    f"{REMOVED_FEATURE} unavailable: seed={seed}, policy={policy}"
                )

            selected_all = common_features + [REMOVED_FEATURE]
            missing_features = [
                f for f in selected_all if f not in feature_positions
            ]
            if missing_features:
                raise ValueError(
                    "Missing source features: " + ", ".join(missing_features)
                )

            rows = baseline.set_index("target_row_id").loc[common_ids]
            X_raw = rows[source_features].to_numpy(dtype=float)
            if not np.isfinite(X_raw).all():
                raise ValueError(
                    f"Non-finite input data: seed={seed}, policy={policy}"
                )

            X_scaled = scaler.transform(X_raw)
            if not np.isfinite(X_scaled).all():
                raise ValueError(
                    f"Non-finite scaled data: seed={seed}, policy={policy}"
                )

            selected_indices = [
                feature_positions[f] for f in selected_all
            ]
            X_selected = np.clip(
                X_scaled[:, selected_indices],
                -CLUSTER_SCALE_CLIP,
                CLUSTER_SCALE_CLIP,
            )

            flow_iat_min = X_selected[:, -1]
            flow_iat_min_raw = rows[REMOVED_FEATURE].to_numpy(dtype=float)
            if not np.isfinite(flow_iat_min_raw).all():
                raise ValueError("Non-finite raw Flow IAT Min values")

            n = len(rows)
            if n < max(CLUSTER_CANDIDATES):
                print(f"Skipping: only {n} common rows")
                continue

            for variant, excluded_features in EXPERIMENT_VARIANTS.items():
                control_features = [
                    f for f in common_features
                    if f not in excluded_features
                ]

                if len(control_features) < max(CLUSTER_CANDIDATES):
                    raise ValueError(
                        f"{variant}: too few features ({len(control_features)})"
                    )

                control_indices = [
                    selected_all.index(f) for f in control_features
                ]
                X_control = X_selected[:, control_indices]

                if X_control.shape[1] != len(control_features):
                    raise RuntimeError("Control feature matrix mismatch")

                if not np.isfinite(X_control).all():
                    raise ValueError(f"Non-finite matrix in {variant}")

                print(
                    f"{variant}: {len(control_features)} features; "
                    f"{n} common FPs"
                )

                X_full = np.column_stack([X_control, flow_iat_min])
                d_total = pdist(X_full, metric="sqeuclidean")
                d_removed = pdist(
                    flow_iat_min.reshape(-1, 1), metric="sqeuclidean"
                )
                d_control = pdist(X_control, metric="sqeuclidean")

                i, j = np.triu_indices(n, k=1)

                for k in CLUSTER_CANDIDATES:
                    model = KMeans(
                        n_clusters=k,
                        random_state=RANDOM_STATE,
                        n_init=20,
                    )
                    labels = model.fit_predict(X_control)
                    unique_labels = np.unique(labels)

                    cluster_labels.extend([
                        {
                            "target_row_id": row_id,
                            "experiment_variant": variant,
                            "sample_seed": seed,
                            "overlap_policy": policy,
                            "k": k,
                            "cluster": int(cluster_id),
                        }
                        for row_id, cluster_id in zip(rows.index, labels)
                    ])

                    unique_labels = np.unique(labels)

                    if len(unique_labels) < 2:
                        continue

                    same_cluster = labels[i] == labels[j]
                    within = summarize_pairs(
                        d_removed, d_total, d_control, same_cluster
                    )
                    between = summarize_pairs(
                        d_removed, d_total, d_control, ~same_cluster
                    )

                    for group_name, metrics in (
                        ("within_cluster", within),
                        ("between_clusters", between),
                    ):
                        distance_results.append({
                            "experiment_variant": variant,
                            "sample_seed": seed,
                            "overlap_policy": policy,
                            "k": k,
                            "pair_group": group_name,
                            "n_common_fp": n,
                            "n_common_features": X_control.shape[1],
                            **metrics,
                        })

                    groups = {}
                    for cluster_id in unique_labels:
                        mask = labels == cluster_id
                        values = flow_iat_min_raw[mask]
                        groups[int(cluster_id)] = values
                        cluster_profiles.append({
                            "experiment_variant": variant,
                            "sample_seed": seed,
                            "overlap_policy": policy,
                            "k": k,
                            "cluster": int(cluster_id),
                            "n_samples": int(len(values)),
                            "cluster_fraction": float(len(values) / n),
                            "flow_iat_min_raw_mean": float(np.mean(values)),
                            "flow_iat_min_raw_std": float(np.std(values)),
                            "flow_iat_min_raw_median": float(np.median(values)),
                            "flow_iat_min_raw_q25": float(np.quantile(values, 0.25)),
                            "flow_iat_min_raw_q75": float(np.quantile(values, 0.75)),
                        })

                    try:
                        kw = kruskal(*groups.values())
                        statistic = float(kw.statistic)
                        p_value = float(kw.pvalue)
                        effect = calculate_kw_effect_size(
                            statistic, len(groups), n
                        )
                    except ValueError:
                        statistic = np.nan
                        p_value = np.nan
                        effect = np.nan

                    test_results.append({
                        "experiment_variant": variant,
                        "sample_seed": seed,
                        "overlap_policy": policy,
                        "k": k,
                        "n_common_fp": n,
                        "n_common_features": X_control.shape[1],
                        "n_clusters": len(unique_labels),
                        "kruskal_statistic": statistic,
                        "kruskal_p_value": p_value,
                        "kruskal_epsilon_squared": effect,
                    })

                    current = run_posthoc_tests(
                        groups, seed, policy, k
                    )
                    for result in current:
                        result["experiment_variant"] = variant
                    posthoc_results.extend(current)

                    print(
                        f"  k={k}: KW p={p_value:.4g}, "
                        f"epsilon²={effect:.4f}, "
                        f"post-hoc pairs={len(current)}"
                    )

    if not distance_results or not test_results or not posthoc_results:
        raise RuntimeError("No complete direction-control results produced")

    distance_df = pd.DataFrame(distance_results)
    tests_df = pd.DataFrame(test_results)
    profiles_df = pd.DataFrame(cluster_profiles)
    labels_df = pd.DataFrame(cluster_labels)

    ari_results = []

    for (seed, policy, k), group in labels_df.groupby(
        ["sample_seed", "overlap_policy", "k"]
    ):
        b = (
            group[group["experiment_variant"] == "B_no_direction"]
            .set_index("target_row_id")["cluster"]
            .sort_index()
        )

        c = (
            group[group["experiment_variant"] == "C_no_direction_no_other_iat"]
            .set_index("target_row_id")["cluster"]
            .sort_index()
        )

        if b.empty or c.empty or not b.index.equals(c.index):
            raise ValueError(
                f"Missing or different FP rows for ARI: seed={seed}, "
                f"policy={policy}, k={k}"
            )

        ari_results.append({
            "sample_seed": seed,
            "overlap_policy": policy,
            "k": k,
            "n_common_fp": len(b),
            "adjusted_rand_index": float(
                adjusted_rand_score(b.to_numpy(), c.to_numpy())
            ),
        })

    ari_df = pd.DataFrame(ari_results)
    posthoc_df = pd.DataFrame(posthoc_results)

    # Holm correction across both experiment variants within each
    # sample seed / overlap policy / k family.
    posthoc_df["holm_adjusted_p_value"] = np.nan
    posthoc_df["significant_holm_0_05"] = False

    for _, indices in posthoc_df.groupby(
        ["sample_seed", "overlap_policy", "k"]
    ).groups.items():
        adjusted = holm_adjust(
            posthoc_df.loc[indices, "p_value"].to_numpy()
        )
        posthoc_df.loc[indices, "holm_adjusted_p_value"] = adjusted
        posthoc_df.loc[indices, "significant_holm_0_05"] = (
            adjusted < 0.05
        )

    # FDR correction across all variants, seeds, policies and k values.
    tests_df["kruskal_fdr_q_value"] = benjamini_hochberg(
        tests_df["kruskal_p_value"].to_numpy()
    )

    CONTROL_OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    outputs = (
        (DISTANCE_FILE, distance_df),
        (TESTS_FILE, tests_df),
        (PROFILES_FILE_OUT, profiles_df),
        (POSTHOC_FILE, posthoc_df),
        (LABELS_FILE, labels_df),
        (ARI_FILE, ari_df),
    )

    for output_path, dataframe in outputs:
        dataframe.to_csv(output_path, index=False, mode="x")
        print(f"Created: {output_path}")

    print("\\nDIRECTION-CONTROL EXPERIMENT COMPLETED")
    print(
        tests_df.groupby(["experiment_variant", "k"]).agg(
            n_runs=("kruskal_p_value", "count"),
            significant_raw=("kruskal_p_value", lambda x: (x < 0.05).sum()),
            mean_epsilon_squared=("kruskal_epsilon_squared", "mean"),
            mean_fdr_q=("kruskal_fdr_q_value", "mean"),
        ).to_string()
    )


if __name__ == "__main__":
    run()
