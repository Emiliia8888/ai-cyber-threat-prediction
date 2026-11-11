from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from sklearn.cluster import KMeans
from sklearn.impute import SimpleImputer
from sklearn.metrics import adjusted_rand_score, silhouette_score
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import RobustScaler

from evaluate_tcp_sampling_stability import (
    FILES,
    SAMPLE_SEEDS,
    load_tcp_sample,
)

from analyze_infiltration_fp_clusters import (
    RANDOM_STATE,
    CLUSTER_CANDIDATES,
    CLUSTER_SCALE_CLIP,
    SOURCE_NAME,
    TARGET_NAME,
    resolve_path,
)


PROJECT_ROOT = Path(__file__).resolve().parents[3]

INPUT_DIR = (
    PROJECT_ROOT
    / "reports"
    / "behavior_relabeling_v2"
    / "fp_cluster_analysis_overlap_ablation"
)

OUTPUT_DIR = (
    PROJECT_ROOT
    / "reports"
    / "behavior_relabeling_v2"
    / "fp_cluster_feature_redundancy"
)

ASSIGNMENTS_FILE = INPUT_DIR / "fp_cluster_assignments.csv"

BASELINE = "baseline_all_76"
ABLATION = "without_flow_iat_min"

OVERLAP_POLICIES = ["overlap_kept", "overlap_removed"]

DUPLICATE_GROUPS = [
    [
        "Total Fwd Packets",
        "Subflow Fwd Packets",
    ],
    [
        "Total Backward Packets",
        "Subflow Bwd Packets",
    ],
    [
        "Fwd Packets Length Total",
        "Subflow Fwd Bytes",
    ],
    [
        "Fwd Packet Length Mean",
        "Avg Fwd Segment Size",
    ],
    [
        "Bwd Packet Length Mean",
        "Avg Bwd Segment Size",
    ],
    [
        "Fwd PSH Flags",
        "SYN Flag Count",
    ],
    [
        "Bwd PSH Flags",
        "Bwd URG Flags",
        "Fwd Avg Bytes/Bulk",
        "Fwd Avg Packets/Bulk",
        "Fwd Avg Bulk Rate",
        "Bwd Avg Bytes/Bulk",
        "Bwd Avg Packets/Bulk",
        "Bwd Avg Bulk Rate",
    ],
    [
        "Fwd URG Flags",
        "CWE Flag Count",
    ],
]

METADATA_COLUMNS = {
    "source",
    "target",
    "variant",
    "sample_seed",
    "target_position",
    "target_row_id",
    "cluster",
    "feature_variant",
    "overlap_policy",
}


def load_source_scaler(seed: int):
    """Reproduce the original source-train imputation and scaling."""

    source_path = resolve_path(FILES[SOURCE_NAME])

    source_X, source_y = load_tcp_sample(
        source_path,
        sample_seed=seed,
    )

    X_train, _, y_train, _ = train_test_split(
        source_X,
        source_y,
        test_size=0.20,
        random_state=RANDOM_STATE,
        stratify=source_y,
    )

    imputer = SimpleImputer(strategy="median")
    X_train_imputed = imputer.fit_transform(X_train)

    scaler = RobustScaler()
    scaler.fit(X_train_imputed)

    return list(source_X.columns), scaler


def get_variant_rows(
    assignments: pd.DataFrame,
    seed: int,
    variant: str,
    overlap_policy: str,
) -> pd.DataFrame:

    result = assignments.loc[
        (assignments["source"] == SOURCE_NAME)
        & (assignments["target"] == TARGET_NAME)
        & (assignments["sample_seed"] == seed)
        & (assignments["feature_variant"] == variant)
        & (assignments["overlap_policy"] == overlap_policy)
    ].copy()

    if result["target_row_id"].duplicated().any():
        raise ValueError(
            f"Duplicate target_row_id: seed={seed}, "
            f"variant={variant}, policy={overlap_policy}"
        )

    return result


def build_feature_variants(
    source_features: list[str],
    raw_values: np.ndarray,
):
    """Build full, deduplicated, and deduplicated-without-constants sets."""

    feature_set = set(source_features)

    for group in DUPLICATE_GROUPS:
        missing = set(group) - feature_set
        if missing:
            raise ValueError(
                f"Duplicate group contains missing features: {missing}"
            )

    # Keep the first feature in every duplicate group.
    features_to_remove = {
        feature
        for group in DUPLICATE_GROUPS
        for feature in group[1:]
    }

    deduplicated_features = [
        feature
        for feature in source_features
        if feature not in features_to_remove
    ]

    # Identify features constant on the current common FP rows.
    constant_features = {
        feature
        for index, feature in enumerate(source_features)
        if np.unique(raw_values[:, index]).size <= 1
    }

    deduplicated_nonconstant_features = [
        feature
        for feature in deduplicated_features
        if feature not in constant_features
    ]

    variants = {
        "full_76": source_features,
        "deduplicated": deduplicated_features,
        "deduplicated_constants_removed": (
            deduplicated_nonconstant_features
        ),
    }

    return variants, sorted(constant_features)


def calculate_scaling_diagnostics(
    raw_values: np.ndarray,
    scaled_values: np.ndarray,
    feature_positions: dict[str, int],
    seed: int,
    policy: str,
) -> list[dict]:

    diagnostics = []

    for group_index, group in enumerate(
        DUPLICATE_GROUPS,
        start=1,
    ):
        reference_feature = group[0]
        reference_index = feature_positions[reference_feature]

        for feature in group[1:]:
            feature_index = feature_positions[feature]

            raw_reference = raw_values[:, reference_index]
            raw_feature = raw_values[:, feature_index]

            scaled_reference = scaled_values[:, reference_index]
            scaled_feature = scaled_values[:, feature_index]

            clipped_reference = np.clip(
                scaled_reference,
                -CLUSTER_SCALE_CLIP,
                CLUSTER_SCALE_CLIP,
            )

            clipped_feature = np.clip(
                scaled_feature,
                -CLUSTER_SCALE_CLIP,
                CLUSTER_SCALE_CLIP,
            )

            diagnostics.append({
                "sample_seed": seed,
                "overlap_policy": policy,
                "duplicate_group": group_index,
                "reference_feature": reference_feature,
                "compared_feature": feature,
                "raw_exact_equal": np.array_equal(
                    raw_reference,
                    raw_feature,
                ),
                "scaled_exact_equal": np.array_equal(
                    scaled_reference,
                    scaled_feature,
                ),
                "scaled_max_abs_difference": float(
                    np.max(
                        np.abs(
                            scaled_reference - scaled_feature
                        )
                    )
                ),
                "clipped_exact_equal": np.array_equal(
                    clipped_reference,
                    clipped_feature,
                ),
                "clipped_max_abs_difference": float(
                    np.max(
                        np.abs(
                            clipped_reference - clipped_feature
                        )
                    )
                ),
            })

    return diagnostics


def run_experiment():

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    if not ASSIGNMENTS_FILE.exists():
        raise FileNotFoundError(ASSIGNMENTS_FILE)

    assignments = pd.read_csv(ASSIGNMENTS_FILE)

    feature_columns = [
        column
        for column in assignments.columns
        if column not in METADATA_COLUMNS
    ]

    detail_results = []
    pairwise_results = []
    scaling_diagnostics = []

    for seed in SAMPLE_SEEDS:

        print("\n" + "=" * 80)
        print(f"SEED {seed}")
        print("=" * 80)

        source_features, scaler = load_source_scaler(seed)

        if feature_columns != source_features:
            missing = set(source_features) - set(feature_columns)
            extra = set(feature_columns) - set(source_features)

            raise ValueError(
                "Assignment/source feature mismatch. "
                f"Missing={missing}, extra={extra}"
            )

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

            ablation_ids = set(ablation["target_row_id"])

            common_ids = baseline.loc[
                baseline["target_row_id"].isin(ablation_ids),
                "target_row_id",
            ].tolist()

            if len(common_ids) < 20:
                print(
                    f"Skipping: only {len(common_ids)} common FPs"
                )
                continue

            baseline_common = (
                baseline
                .set_index("target_row_id")
                .loc[common_ids]
            )

            # Use the same imputed target values for every variant.
            X_raw = baseline_common[source_features].to_numpy(
                dtype=float
            )

            if not np.isfinite(X_raw).all():
                raise ValueError(
                    f"Non-finite values: seed={seed}, policy={policy}"
                )

            # Apply the original source-train-fitted scaler.
            X_scaled_all = scaler.transform(X_raw)

            X_scaled_all = np.clip(
                X_scaled_all,
                -CLUSTER_SCALE_CLIP,
                CLUSTER_SCALE_CLIP,
            )

            variants, constant_features = build_feature_variants(
                source_features,
                X_raw,
            )

            print(f"Common FP rows: {len(common_ids)}")
            print(f"Full features: {len(variants['full_76'])}")
            print(
                "Deduplicated features: "
                f"{len(variants['deduplicated'])}"
            )
            print(
                "Deduplicated, constants removed: "
                f"{len(variants['deduplicated_constants_removed'])}"
            )
            print(
                "Constant features on common rows: "
                f"{len(constant_features)}"
            )

            if constant_features:
                print("Constant feature names:")
                for feature in constant_features:
                    print(f"  {feature}")

            scaling_diagnostics.extend(
                calculate_scaling_diagnostics(
                    X_raw,
                    X_scaled_all,
                    feature_positions,
                    seed,
                    policy,
                )
            )

            variant_labels = {}

            for variant_name, selected_features in variants.items():

                indices = [
                    feature_positions[feature]
                    for feature in selected_features
                ]

                X_variant = X_scaled_all[:, indices]

                if X_variant.shape[1] < 2:
                    raise ValueError(
                        f"Not enough features in {variant_name}"
                    )

                print(
                    f"\nVariant: {variant_name}, "
                    f"features={X_variant.shape[1]}"
                )

                for k in CLUSTER_CANDIDATES:

                    if k >= len(common_ids):
                        continue

                    model = KMeans(
                        n_clusters=k,
                        random_state=RANDOM_STATE,
                        n_init=20,
                    )

                    labels = model.fit_predict(X_variant)

                    n_clusters_found = len(np.unique(labels))

                    if n_clusters_found < 2:
                        continue

                    silhouette = silhouette_score(
                        X_variant,
                        labels,
                        sample_size=min(2000, len(common_ids)),
                        random_state=RANDOM_STATE,
                    )

                    cluster_sizes = np.bincount(labels)

                    inertia = float(model.inertia_)

                    detail_results.append({
                        "sample_seed": seed,
                        "overlap_policy": policy,
                        "variant": variant_name,
                        "n_common_fp": len(common_ids),
                        "n_features": len(selected_features),
                        "k": k,
                        "n_clusters_found": n_clusters_found,
                        "inertia": inertia,
                        "inertia_per_sample": (
                            inertia / len(common_ids)
                        ),
                        "inertia_per_sample_feature": (
                            inertia
                            / (
                                len(common_ids)
                                * len(selected_features)
                            )
                        ),
                        "silhouette": silhouette,
                        "min_cluster_size": int(
                            cluster_sizes.min()
                        ),
                        "max_cluster_size": int(
                            cluster_sizes.max()
                        ),
                    })

                    variant_labels[(variant_name, k)] = labels

                    print(
                        f"k={k}: inertia={inertia:.4f}, "
                        f"normalized inertia="
                        f"{inertia / (len(common_ids) * len(selected_features)):.6f}, "
                        f"silhouette={silhouette:.6f}"
                    )

            # Compare partitions on exactly the same rows.
            for k in CLUSTER_CANDIDATES:

                available = [
                    name
                    for name in variants
                    if (name, k) in variant_labels
                ]

                for i, variant_a in enumerate(available):
                    for variant_b in available[i + 1:]:

                        ari = adjusted_rand_score(
                            variant_labels[(variant_a, k)],
                            variant_labels[(variant_b, k)],
                        )

                        pairwise_results.append({
                            "sample_seed": seed,
                            "overlap_policy": policy,
                            "k": k,
                            "variant_a": variant_a,
                            "variant_b": variant_b,
                            "ari": ari,
                        })

                        print(
                            f"Partition comparison k={k}: "
                            f"{variant_a} vs {variant_b}, "
                            f"ARI={ari:.6f}"
                        )

    if not detail_results:
        raise RuntimeError("No valid clustering results.")

    detail_df = pd.DataFrame(detail_results)
    pairwise_df = pd.DataFrame(pairwise_results)
    diagnostics_df = pd.DataFrame(scaling_diagnostics)

    detail_file = OUTPUT_DIR / "duplicate_ablation_metrics.csv"
    summary_file = OUTPUT_DIR / "duplicate_ablation_summary.csv"
    pairwise_file = OUTPUT_DIR / "duplicate_ablation_pairwise_ari.csv"
    pairwise_summary_file = (
        OUTPUT_DIR / "duplicate_ablation_pairwise_ari_summary.csv"
    )
    diagnostics_file = (
        OUTPUT_DIR / "duplicate_scaling_diagnostics.csv"
    )

    detail_df.to_csv(detail_file, index=False)
    pairwise_df.to_csv(pairwise_file, index=False)
    diagnostics_df.to_csv(diagnostics_file, index=False)

    summary = (
        detail_df
        .groupby(["k", "variant"])
        .agg(
            n_runs=("silhouette", "count"),
            n_features_mean=("n_features", "mean"),
            inertia_per_sample_mean=(
                "inertia_per_sample",
                "mean",
            ),
            normalized_inertia_mean=(
                "inertia_per_sample_feature",
                "mean",
            ),
            silhouette_mean=("silhouette", "mean"),
            silhouette_std=("silhouette", "std"),
            silhouette_min=("silhouette", "min"),
            silhouette_max=("silhouette", "max"),
        )
        .reset_index()
    )

    summary.to_csv(summary_file, index=False)

    if not pairwise_df.empty:
        pairwise_summary = (
            pairwise_df
            .groupby(["k", "variant_a", "variant_b"])
            .agg(
                n_runs=("ari", "count"),
                ari_mean=("ari", "mean"),
                ari_std=("ari", "std"),
                ari_min=("ari", "min"),
                ari_max=("ari", "max"),
            )
            .reset_index()
        )
    else:
        pairwise_summary = pd.DataFrame()

    pairwise_summary.to_csv(
        pairwise_summary_file,
        index=False,
    )

    print("\n" + "=" * 80)
    print("EXACT DUPLICATE FEATURE ABLATION COMPLETED")
    print("=" * 80)

    print(f"\nDetailed metrics: {detail_file}")
    print(f"Metrics summary: {summary_file}")
    print(f"Pairwise ARI: {pairwise_file}")
    print(f"Pairwise ARI summary: {pairwise_summary_file}")
    print(f"Scaling diagnostics: {diagnostics_file}")

    print("\n=== METRICS SUMMARY ===")
    print(summary.to_string(index=False))

    print("\n=== PAIRWISE ARI SUMMARY ===")
    if not pairwise_summary.empty:
        print(pairwise_summary.to_string(index=False))

    print("\n=== SCALING DIAGNOSTICS ===")
    if not diagnostics_df.empty:
        print(
            diagnostics_df.groupby(
                ["reference_feature", "compared_feature"]
            ).agg(
                raw_equal_fraction=("raw_exact_equal", "mean"),
                scaled_equal_fraction=("scaled_exact_equal", "mean"),
                clipped_equal_fraction=("clipped_exact_equal", "mean"),
                max_scaled_difference=(
                    "scaled_max_abs_difference",
                    "max",
                ),
            ).to_string()
        )


if __name__ == "__main__":
    run_experiment()
