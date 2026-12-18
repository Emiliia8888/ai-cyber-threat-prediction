
import numpy as np
import pandas as pd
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


FEATURE = "Flow IAT Min"

OUTPUT_FILE = OUTPUT_DIR / "flow_iat_min_profile_stability.csv"
SUMMARY_FILE = OUTPUT_DIR / "flow_iat_min_profile_stability_summary.csv"
POLICY_FILE = OUTPUT_DIR / "flow_iat_min_policy_comparison.csv"


def describe_ordered_clusters(labels, values):
    """Describe clusters ordered by Flow IAT Min median, low to high."""

    descriptions = []

    cluster_ids = np.unique(labels)

    ordered_clusters = []

    for cluster_id in cluster_ids:
        cluster_values = values[labels == cluster_id]

        ordered_clusters.append(
            (
                float(np.median(cluster_values)),
                int(cluster_id),
            )
        )

    ordered_clusters.sort(key=lambda item: item[0])

    for ordered_group, (_, cluster_id) in enumerate(ordered_clusters):

        cluster_values = values[labels == cluster_id]

        n = len(cluster_values)

        descriptions.append(
            {
                "ordered_group": ordered_group,
                "original_cluster": cluster_id,
                "n": n,
                "proportion": n / len(values),
                "median": float(np.median(cluster_values)),
                "q1": float(np.quantile(cluster_values, 0.25)),
                "q3": float(np.quantile(cluster_values, 0.75)),
                "mean": float(np.mean(cluster_values)),
                "minimum": float(np.min(cluster_values)),
                "maximum": float(np.max(cluster_values)),
            }
        )

    return descriptions


def run():

    output_files = (OUTPUT_FILE, SUMMARY_FILE, POLICY_FILE)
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

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    assignments = pd.read_csv(ASSIGNMENTS_FILE)
    profiles = pd.read_csv(PROFILES_FILE)

    detailed_rows = []

    completed_runs = 0

    total_runs = (
        len(SAMPLE_SEEDS)
        * len(OVERLAP_POLICIES)
        * len(CLUSTER_CANDIDATES)
    )

    for seed in SAMPLE_SEEDS:

        print("\n" + "=" * 80)
        print(f"SEED {seed}")
        print("=" * 80)

        source_features, imputer, scaler = load_source_scaler(seed)

        feature_positions = {
            name: index
            for index, name in enumerate(source_features)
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

            baseline_ids = set(baseline["target_row_id"])
            ablation_ids = set(ablation["target_row_id"])

            common_ids = baseline.loc[
                baseline["target_row_id"].isin(ablation_ids),
                "target_row_id",
            ].tolist()

            if not common_ids:
                print("WARNING: no common rows; skipping")
                continue

            # Important: use baseline rows as the source of feature values.
            # This follows the already validated common-row analysis pipeline.
            rows = (
                baseline
                .set_index("target_row_id")
                .loc[common_ids]
            )

            if FEATURE not in rows.columns:
                raise ValueError(
                    f"{FEATURE!r} is missing from baseline rows"
                )

            # Obtain the feature set used by the ablation variant.
            ablation_features = get_usable_features(
                profiles,
                seed,
                ABLATION,
                policy,
            )

            ablation_features = [
                feature
                for feature in ablation_features
                if feature != REMOVED_FEATURE
            ]

            missing_features = [
                feature
                for feature in ablation_features
                if feature not in feature_positions
            ]

            if missing_features:
                raise ValueError(
                    f"Features missing from source scaler: "
                    f"{missing_features}"
                )

            # Reproduce the validated preprocessing pipeline.
            X_raw = rows[source_features].to_numpy(dtype=float)

            if not np.isfinite(X_raw).all():
                bad_count = int((~np.isfinite(X_raw)).sum())

                raise ValueError(
                    f"Non-finite values in baseline feature matrix: "
                    f"seed={seed}, policy={policy}, "
                    f"count={bad_count}"
                )

            X_scaled_all = scaler.transform(X_raw)

            ablation_indices = [
                feature_positions[feature]
                for feature in ablation_features
            ]

            X = np.clip(
                X_scaled_all[:, ablation_indices],
                -CLUSTER_SCALE_CLIP,
                CLUSTER_SCALE_CLIP,
            )

            flow_values = pd.to_numeric(
                rows[FEATURE],
                errors="coerce",
            ).to_numpy(dtype=float)

            if not np.isfinite(flow_values).all():
                raise ValueError(
                    f"Non-finite {FEATURE} values: "
                    f"seed={seed}, policy={policy}"
                )

            if not np.isfinite(X).all():
                raise ValueError(
                    f"Non-finite scaled matrix: "
                    f"seed={seed}, policy={policy}"
                )

            print(f"Common rows: {len(rows)}")
            print(f"Ablation features: {len(ablation_features)}")

            for k in CLUSTER_CANDIDATES:

                if len(rows) <= k:
                    print(f"Skipping k={k}: insufficient rows")
                    continue

                model = KMeans(
                    n_clusters=k,
                    random_state=RANDOM_STATE,
                    n_init=20,
                )

                labels = model.fit_predict(X)

                descriptions = describe_ordered_clusters(
                    labels,
                    flow_values,
                )

                for description in descriptions:

                    detailed_rows.append(
                        {
                            "sample_seed": seed,
                            "overlap_policy": policy,
                            "k": k,
                            "n_common_rows": len(rows),
                            "n_features": len(ablation_features),
                            **description,
                        }
                    )

                medians = [
                    round(item["median"], 3)
                    for item in descriptions
                ]

                proportions = [
                    round(item["proportion"], 4)
                    for item in descriptions
                ]

                print(
                    f"k={k}: "
                    f"ordered medians={medians}; "
                    f"proportions={proportions}"
                )

                completed_runs += 1

    if not detailed_rows:
        raise RuntimeError(
            "No profile results were produced."
        )

    detailed = pd.DataFrame(detailed_rows)

    detailed.to_csv(
        OUTPUT_FILE,
        index=False,
        mode="x",
    )

    # Aggregate by semantic group order, not arbitrary KMeans labels.
    summary = (
        detailed
        .groupby(
            ["k", "ordered_group"],
            as_index=False,
        )
        .agg(
            n_runs=("sample_seed", "count"),
            median_cluster_size=("n", "median"),
            min_cluster_size=("n", "min"),
            max_cluster_size=("n", "max"),
            median_proportion=("proportion", "median"),
            min_proportion=("proportion", "min"),
            max_proportion=("proportion", "max"),
            median_of_medians=("median", "median"),
            min_of_medians=("median", "min"),
            max_of_medians=("median", "max"),
            median_q1=("q1", "median"),
            median_q3=("q3", "median"),
            median_mean=("mean", "median"),
        )
    )

    summary.to_csv(
        SUMMARY_FILE,
        index=False,
        mode="x",
    )

    # Compare overlap policies within each seed, k and ordered group.
    policy_comparison = detailed.pivot_table(
        index=[
            "sample_seed",
            "k",
            "ordered_group",
        ],
        columns="overlap_policy",
        values=[
            "n",
            "proportion",
            "median",
            "q1",
            "q3",
        ],
        aggfunc="first",
    ).reset_index()

    policy_comparison.columns = [
        "_".join(
            str(part)
            for part in column
            if str(part)
        )
        if isinstance(column, tuple)
        else str(column)
        for column in policy_comparison.columns
    ]

    policy_comparison.to_csv(
        POLICY_FILE,
        index=False,
        mode="x",
    )

    print("\n" + "=" * 80)
    print("PROFILE STABILITY ANALYSIS COMPLETED")
    print("=" * 80)

    print(f"Completed runs: {completed_runs}/{total_runs}")
    print(f"Detailed rows: {len(detailed)}")

    print(f"\nSaved: {OUTPUT_FILE}")
    print(f"Saved: {SUMMARY_FILE}")
    print(f"Saved: {POLICY_FILE}")

    print("\nSUMMARY:")
    print(summary.to_string(index=False))


if __name__ == "__main__":
    run()
