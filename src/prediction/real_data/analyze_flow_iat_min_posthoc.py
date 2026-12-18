
from __future__ import annotations

from itertools import combinations

import numpy as np
import pandas as pd

from scipy.stats import mannwhitneyu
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


OMNIBUS_FILE = (
    OUTPUT_DIR / "flow_iat_min_cluster_association.csv"
)

OUTPUT_FILE = (
    OUTPUT_DIR / "flow_iat_min_posthoc.csv"
)

SUMMARY_FILE = (
    OUTPUT_DIR / "flow_iat_min_posthoc_summary.csv"
)


def holm_adjust(p_values: np.ndarray) -> np.ndarray:
    """
    Holm step-down correction.
    Returns adjusted p-values in original order.
    """
    p_values = np.asarray(p_values, dtype=float)

    if p_values.ndim != 1:
        raise ValueError("p_values must be one-dimensional")

    if not np.isfinite(p_values).all():
        raise ValueError("Non-finite p-values detected")

    if ((p_values < 0) | (p_values > 1)).any():
        raise ValueError("p-values must be between 0 and 1")

    n = len(p_values)

    if n == 0:
        return np.array([], dtype=float)

    order = np.argsort(p_values)
    sorted_p = p_values[order]

    factors = n - np.arange(n)

    adjusted_sorted = sorted_p * factors

    adjusted_sorted = np.maximum.accumulate(adjusted_sorted)
    adjusted_sorted = np.clip(adjusted_sorted, 0.0, 1.0)

    adjusted = np.empty(n, dtype=float)
    adjusted[order] = adjusted_sorted

    return adjusted


def rank_biserial_correlation(
    x: np.ndarray,
    y: np.ndarray,
) -> float:
    """
    Rank-biserial correlation based on Mann-Whitney U.

    Positive values indicate that values in x tend to be
    greater than values in y.
    """
    result = mannwhitneyu(
        x,
        y,
        alternative="two-sided",
        method="asymptotic",
    )

    u_stat = float(result.statistic)

    return float(
        (2.0 * u_stat) / (len(x) * len(y)) - 1.0
    )


def describe_group(values: np.ndarray) -> dict:
    return {
        "n": int(len(values)),
        "median": float(np.median(values)),
        "q1": float(np.percentile(values, 25)),
        "q3": float(np.percentile(values, 75)),
        "mean": float(np.mean(values)),
    }


def run():
    output_files = (OUTPUT_FILE, SUMMARY_FILE)
    existing_outputs = [path for path in output_files if path.exists()]
    if existing_outputs:
        raise FileExistsError(
            "Refusing to overwrite existing outputs: "
            + ", ".join(str(path) for path in existing_outputs)
        )
    input_files = (OMNIBUS_FILE, ASSIGNMENTS_FILE, PROFILES_FILE)
    missing_inputs = [path for path in input_files if not path.is_file()]
    if missing_inputs:
        raise FileNotFoundError(
            "Required input files not found: "
            + ", ".join(str(path) for path in missing_inputs)
        )

    if not OMNIBUS_FILE.exists():
        raise FileNotFoundError(
            f"Missing omnibus results: {OMNIBUS_FILE}"
        )

    omnibus = pd.read_csv(OMNIBUS_FILE)

    required_columns = {
        "sample_seed",
        "overlap_policy",
        "k",
        "p_value_fdr",
        "significant_fdr_0_05",
    }

    missing = required_columns - set(omnibus.columns)

    if missing:
        raise ValueError(
            f"Missing columns in omnibus results: {sorted(missing)}"
        )

    significant = omnibus[
        omnibus["significant_fdr_0_05"].astype(bool)
    ]

    assignments = pd.read_csv(ASSIGNMENTS_FILE)
    profiles = pd.read_csv(PROFILES_FILE)

    results = []

    print("=" * 70)
    print("FLOW IAT MIN POST-HOC ANALYSIS")
    print("=" * 70)

    print(
        f"\nSignificant omnibus configurations: "
        f"{len(significant)}"
    )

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
            if not common_ids:
                raise ValueError(
                    f"No common FP rows for seed={seed}, policy={policy}"
                )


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

            if not common_features:
                raise ValueError(
                    f"No common usable features for seed={seed}, policy={policy}"
                )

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
                    f"Non-finite values: seed={seed}, "
                    f"policy={policy}"
                )

            X_scaled = scaler.transform(X_raw)

            missing_positions = [
                feature for feature in common_features
                if feature not in feature_positions
            ]

            if missing_positions:
                raise ValueError(
                    f"Features missing from source scaler: {missing_positions}"
                )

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

            if not np.isfinite(flow_values).all():
                raise ValueError(
                    f"Non-finite {REMOVED_FEATURE} values: seed={seed}, policy={policy}"
                )

            for k in CLUSTER_CANDIDATES:
                omnibus_row = significant[
                    (significant["sample_seed"] == seed)
                    & (significant["overlap_policy"] == policy)
                    & (significant["k"] == k)
                ]

                if omnibus_row.empty:
                    continue

                model = KMeans(
                    n_clusters=k,
                    random_state=RANDOM_STATE,
                    n_init=20,
                )

                labels = model.fit_predict(X_ablation)

                groups = {
                    cluster: flow_values[labels == cluster]
                    for cluster in range(k)
                }

                if any(len(group) == 0 for group in groups.values()):
                    raise ValueError(
                        f"Empty cluster: seed={seed}, "
                        f"policy={policy}, k={k}"
                    )

                omnibus_fdr_p = float(
                    omnibus_row.iloc[0]["p_value_fdr"]
                )

                print(
                    f"\nPolicy={policy}, k={k}, "
                    f"omnibus FDR p={omnibus_fdr_p:.4e}"
                )

                comparisons = []

                for cluster_a, cluster_b in combinations(
                    range(k), 2
                ):
                    x = groups[cluster_a]
                    y = groups[cluster_b]

                    test = mannwhitneyu(
                        x,
                        y,
                        alternative="two-sided",
                        method="asymptotic",
                    )

                    effect = rank_biserial_correlation(x, y)

                    desc_a = describe_group(x)
                    desc_b = describe_group(y)

                    comparisons.append({
                        "sample_seed": seed,
                        "overlap_policy": policy,
                        "k": k,
                        "omnibus_fdr_p": omnibus_fdr_p,
                        "cluster_a": cluster_a,
                        "cluster_b": cluster_b,
                        "n_a": desc_a["n"],
                        "n_b": desc_b["n"],
                        "median_a": desc_a["median"],
                        "q1_a": desc_a["q1"],
                        "q3_a": desc_a["q3"],
                        "mean_a": desc_a["mean"],
                        "median_b": desc_b["median"],
                        "q1_b": desc_b["q1"],
                        "q3_b": desc_b["q3"],
                        "mean_b": desc_b["mean"],
                        "median_difference_a_minus_b": (
                            desc_a["median"] - desc_b["median"]
                        ),
                        "u_statistic": float(test.statistic),
                        "p_value": float(test.pvalue),
                        "rank_biserial": effect,
                    })

                # Holm correction within each seed/policy/k family.
                adjusted = holm_adjust(
                    np.array([
                        item["p_value"]
                        for item in comparisons
                    ])
                )

                for item, adjusted_p in zip(
                    comparisons, adjusted
                ):
                    item["p_value_holm"] = float(adjusted_p)
                    item["significant_holm_0_05"] = (
                        adjusted_p < 0.05
                    )

                    results.append(item)

                    print(
                        f"  C{item['cluster_a']} vs "
                        f"C{item['cluster_b']}: "
                        f"median {item['median_a']:.4f} vs "
                        f"{item['median_b']:.4f}, "
                        f"rank-biserial="
                        f"{item['rank_biserial']:.4f}, "
                        f"Holm p={adjusted_p:.4e}"
                    )

    if not results:
        raise RuntimeError(
            "No post-hoc comparisons were generated"
        )

    results_df = pd.DataFrame(results)

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    results_df.to_csv(OUTPUT_FILE, index=False, mode="x")

    summary = (
        results_df.groupby(
            ["k", "overlap_policy", "cluster_a", "cluster_b"]
        )
        .agg(
            n_comparisons=("p_value", "count"),
            significant_tests=("significant_holm_0_05", "sum"),
            median_p_holm=("p_value_holm", "median"),
            median_rank_biserial=("rank_biserial", "median"),
            mean_rank_biserial=("rank_biserial", "mean"),
            median_difference=("median_difference_a_minus_b", "median"),
            median_a_overall=("median_a", "median"),
            median_b_overall=("median_b", "median"),
        )
        .reset_index()
    )

    summary.to_csv(SUMMARY_FILE, index=False, mode="x")

    print("\n" + "=" * 70)
    print("FLOW IAT MIN POST-HOC ANALYSIS COMPLETED")
    print("=" * 70)

    print("\nSummary:")
    print(summary.to_string(index=False))

    print(f"\nDetailed results: {OUTPUT_FILE}")
    print(f"Summary: {SUMMARY_FILE}")


if __name__ == "__main__":
    run()
