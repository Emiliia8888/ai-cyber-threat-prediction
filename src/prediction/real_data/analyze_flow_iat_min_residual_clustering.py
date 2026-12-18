

from __future__ import annotations

import numpy as np
import pandas as pd

from scipy.stats import kruskal

from sklearn.cluster import KMeans
from sklearn.metrics import adjusted_rand_score, silhouette_score
from sklearn.preprocessing import RobustScaler

from evaluate_tcp_sampling_stability import SAMPLE_SEEDS

from analyze_infiltration_fp_clusters import (
    CLUSTER_CANDIDATES,
    CLUSTER_SCALE_CLIP,
    RANDOM_STATE,
)

from analyze_flow_iat_min_conditional_information import (
    EXCLUDED_FEATURES_C,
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


# ============================================================
# CONFIGURATION
# ============================================================

SOURCE_NAME = "Infil2"
TARGET_NAME = "Infil1"

CONDITIONAL_DIR = (
    OUTPUT_DIR.parent / "fp_cluster_flow_iat_conditional_information"
)

PREDICTIONS_FILE = (
    CONDITIONAL_DIR / "conditional_oof_predictions.csv"
)

OUTPUT_DIR_RESIDUAL = (
    OUTPUT_DIR.parent / "fp_cluster_flow_iat_residual_clustering"
)

COMPARISON_FILE = (
    OUTPUT_DIR_RESIDUAL / "residual_clustering_comparison.csv"
)

ASSIGNMENT_FILE = (
    OUTPUT_DIR_RESIDUAL / "residual_clustering_assignments.csv"
)

PROFILE_FILE = (
    OUTPUT_DIR_RESIDUAL / "residual_clustering_profiles.csv"
)


# ============================================================
# HELPERS
# ============================================================

def calculate_kw(values, labels):
    values = np.asarray(values, dtype=float)
    labels = np.asarray(labels)

    if len(values) != len(labels):
        raise ValueError("Values and labels have different lengths")

    groups = [
        values[labels == cluster]
        for cluster in np.unique(labels)
    ]

    groups = [
        group
        for group in groups
        if len(group) > 1
    ]

    if len(groups) < 2:
        return np.nan, np.nan

    try:
        result = kruskal(*groups)

        statistic = float(result.statistic)
        p_value = float(result.pvalue)

        n = len(values)
        k = len(groups)

        denominator = n - k

        effect = (
            max(0.0, (statistic - k + 1) / denominator)
            if denominator > 0
            else np.nan
        )

        return p_value, effect

    except ValueError:
        return np.nan, np.nan


def benjamini_hochberg(values):
    values = np.asarray(values, dtype=float)

    result = np.full(len(values), np.nan)

    valid = np.flatnonzero(np.isfinite(values))

    if len(valid) == 0:
        return result

    p_values = values[valid]
    order = np.argsort(p_values)

    sorted_p = p_values[order]
    m = len(sorted_p)

    adjusted = (
        sorted_p * m / np.arange(1, m + 1)
    )

    adjusted = np.minimum.accumulate(
        adjusted[::-1]
    )[::-1]

    result[valid[order]] = np.clip(
        adjusted,
        0,
        1,
    )

    return result


def fit_clusters(X, k):
    if X.ndim != 2:
        raise ValueError("Clustering input must be a 2D array")

    if len(X) <= k:
        raise ValueError(
            f"Not enough samples for k={k}: n={len(X)}"
        )

    if not np.isfinite(X).all():
        raise ValueError("Non-finite values in clustering input")

    model = KMeans(
        n_clusters=k,
        random_state=RANDOM_STATE,
        n_init=20,
    )

    labels = model.fit_predict(X)

    if len(np.unique(labels)) < 2:
        raise ValueError(
            f"Invalid clustering for k={k}"
        )

    silhouette = silhouette_score(
        X,
        labels,
        sample_size=min(2000, len(X)),
        random_state=RANDOM_STATE,
    )

    return labels, float(silhouette)


def validate_required_columns(df, required, name):
    missing = [
        column
        for column in required
        if column not in df.columns
    ]

    if missing:
        raise ValueError(
            f"{name} is missing columns: {missing}"
        )


# ============================================================
# MAIN EXPERIMENT
# ============================================================

def run():

    print("Starting Flow IAT Min residual clustering experiment")

    # --------------------------------------------------------
    # Check input and output files
    # --------------------------------------------------------

    for path in (
        COMPARISON_FILE,
        ASSIGNMENT_FILE,
        PROFILE_FILE,
    ):
        if path.exists():
            raise FileExistsError(
                f"Output already exists: {path}"
            )

    for path in (
        ASSIGNMENTS_FILE,
        PROFILES_FILE,
        PREDICTIONS_FILE,
    ):
        if not path.exists():
            raise FileNotFoundError(path)

    # --------------------------------------------------------
    # Load data
    # --------------------------------------------------------

    print("\nLoading input files...")

    assignments = pd.read_csv(ASSIGNMENTS_FILE)
    profiles = pd.read_csv(PROFILES_FILE)
    predictions = pd.read_csv(PREDICTIONS_FILE)

    validate_required_columns(
        predictions,
        [
            "target_row_id",
            "sample_seed",
            "overlap_policy",
            "model",
            "flow_iat_min_raw",
            "residual_log1p",
        ],
        "OOF predictions",
    )

    # Only ExtraTrees OOF residuals are used.
    predictions = predictions.loc[
        predictions["model"] == "extra_trees"
    ].copy()

    if predictions.empty:
        raise ValueError(
            "No ExtraTrees OOF predictions found"
        )

    # Correct duplicate check: check the DataFrame,
    # not an individual Series.
    if predictions.duplicated(
        [
            "sample_seed",
            "overlap_policy",
            "target_row_id",
        ]
    ).any():
        raise ValueError(
            "Duplicate OOF prediction rows"
        )

    comparison_rows = []
    assignment_rows = []
    profile_rows = []

    # --------------------------------------------------------
    # Iterate through seeds and overlap policies
    # --------------------------------------------------------

    for seed in SAMPLE_SEEDS:

        print(f"\nLoading source scaler for seed={seed}")

        source_features, imputer, scaler = load_source_scaler(seed)

        feature_positions = {
            feature: index
            for index, feature in enumerate(source_features)
        }

        for policy in OVERLAP_POLICIES:

            print(
                f"\nSeed={seed}, policy={policy}"
            )

            # ------------------------------------------------
            # Load baseline and ablation rows
            # ------------------------------------------------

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

            if baseline["target_row_id"].duplicated().any():
                raise ValueError(
                    f"Duplicate baseline row IDs: {seed}, {policy}"
                )

            if ablation["target_row_id"].duplicated().any():
                raise ValueError(
                    f"Duplicate ablation row IDs: {seed}, {policy}"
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
                if (
                    feature in ablation_features
                    and feature != REMOVED_FEATURE
                )
            ]

            control_features = [
                feature
                for feature in common_features
                if feature not in EXCLUDED_FEATURES_C
            ]

            if not control_features:
                raise ValueError(
                    f"No control features for seed={seed}, "
                    f"policy={policy}"
                )

            missing_source_features = [
                feature
                for feature in control_features
                if feature not in feature_positions
            ]

            if missing_source_features:
                raise ValueError(
                    "Control features missing from source scaler: "
                    f"{missing_source_features}"
                )

            # ------------------------------------------------
            # Identify common FP rows
            # ------------------------------------------------

            common_ids = sorted(
                set(baseline["target_row_id"])
                & set(ablation["target_row_id"])
            )

            if len(common_ids) < 20:
                raise ValueError(
                    f"Too few common FPs: {seed}, {policy}"
                )

            rows = (
                baseline
                .set_index("target_row_id")
                .loc[common_ids]
            )

            # ------------------------------------------------
            # Align OOF residuals to the same FP rows
            # ------------------------------------------------

            residual_rows = predictions.loc[
                (predictions["sample_seed"] == seed)
                & (predictions["overlap_policy"] == policy)
            ].copy()

            residual_rows = residual_rows.set_index(
                "target_row_id"
            )

            missing_ids = (
                set(common_ids)
                - set(residual_rows.index)
            )

            if missing_ids:
                raise ValueError(
                    f"Missing OOF residuals: {len(missing_ids)} "
                    f"for seed={seed}, policy={policy}"
                )

            residual_rows = residual_rows.loc[common_ids]

            if not np.array_equal(
                rows.index.to_numpy(),
                residual_rows.index.to_numpy(),
            ):
                raise ValueError(
                    "Row alignment error between features "
                    "and OOF residuals"
                )

            # ------------------------------------------------
            # Prepare control feature matrix C
            # ------------------------------------------------

            validate_required_columns(
                rows,
                source_features,
                "Baseline assignments",
            )

            X_raw = rows[source_features].to_numpy(
                dtype=float
            )

            if not np.isfinite(X_raw).all():
                raise ValueError(
                    "Non-finite source feature values"
                )

            # Apply the original source-train-fitted
            # imputer and RobustScaler.
            X_imputed = imputer.transform(X_raw)
            X_scaled = scaler.transform(X_imputed)

            indices = [
                feature_positions[feature]
                for feature in control_features
            ]

            X_control = np.clip(
                X_scaled[:, indices],
                -CLUSTER_SCALE_CLIP,
                CLUSTER_SCALE_CLIP,
            )

            # Remove constant or non-finite control features.
            usable = (
                np.isfinite(X_control).all(axis=0)
                & (
                    np.nanstd(X_control, axis=0)
                    > 1e-12
                )
            )

            X_control = X_control[:, usable]

            if X_control.shape[1] < 2:
                raise ValueError(
                    "Too few usable control features"
                )

            # ------------------------------------------------
            # Prepare OOF residual and original Flow IAT Min
            # ------------------------------------------------

            residual = residual_rows[
                "residual_log1p"
            ].to_numpy(dtype=float)

            flow_raw = residual_rows[
                "flow_iat_min_raw"
            ].to_numpy(dtype=float)

            if not (
                np.isfinite(residual).all()
                and np.isfinite(flow_raw).all()
            ):
                raise ValueError(
                    "Non-finite residual or Flow IAT Min values"
                )

            if (flow_raw < 0).any():
                raise ValueError(
                    "Negative Flow IAT Min values detected"
                )

            # ------------------------------------------------
            # Add residual as one extra clustering dimension
            # ------------------------------------------------

            # This scaling is descriptive: it makes the
            # residual dimension comparable in scale to the
            # already scaled control dimensions.
            residual_scaled = RobustScaler().fit_transform(
                residual.reshape(-1, 1)
            )

            residual_scaled = np.clip(
                residual_scaled,
                -CLUSTER_SCALE_CLIP,
                CLUSTER_SCALE_CLIP,
            )

            X_augmented = np.column_stack(
                [
                    X_control,
                    residual_scaled.ravel(),
                ]
            )

            print(
                f"FPs={len(common_ids)}, "
                f"C features={X_control.shape[1]}"
            )

            # ------------------------------------------------
            # Compare C against C + residual for each k
            # ------------------------------------------------

            for k in CLUSTER_CANDIDATES:

                print(f"  Clustering k={k}")

                labels_c, silhouette_c = fit_clusters(
                    X_control,
                    k,
                )

                labels_aug, silhouette_aug = fit_clusters(
                    X_augmented,
                    k,
                )

                # ARI measures how much cluster assignments
                # change after adding the residual dimension.
                ari = adjusted_rand_score(
                    labels_c,
                    labels_aug,
                )

                # Residual association with clusters.
                p_res_c, effect_res_c = calculate_kw(
                    residual,
                    labels_c,
                )

                p_res_aug, effect_res_aug = calculate_kw(
                    residual,
                    labels_aug,
                )

                # Original Flow IAT Min association with clusters.
                p_flow_c, effect_flow_c = calculate_kw(
                    flow_raw,
                    labels_c,
                )

                p_flow_aug, effect_flow_aug = calculate_kw(
                    flow_raw,
                    labels_aug,
                )

                comparison_rows.append({
                    "sample_seed": seed,
                    "overlap_policy": policy,
                    "k": k,
                    "n_samples": len(common_ids),
                    "n_control_features": X_control.shape[1],
                    "ari_C_vs_C_plus_residual": float(ari),
                    "silhouette_C": silhouette_c,
                    "silhouette_C_plus_residual": silhouette_aug,
                    "residual_kw_p_C": p_res_c,
                    "residual_kw_effect_C": effect_res_c,
                    "residual_kw_p_augmented": p_res_aug,
                    "residual_kw_effect_augmented": effect_res_aug,
                    "flow_iat_kw_p_C": p_flow_c,
                    "flow_iat_kw_effect_C": effect_flow_c,
                    "flow_iat_kw_p_augmented": p_flow_aug,
                    "flow_iat_kw_effect_augmented": effect_flow_aug,
                })

                # ------------------------------------------------
                # Save individual cluster assignments
                # ------------------------------------------------

                for (
                    row_id,
                    label_c,
                    label_aug,
                    res,
                    flow,
                ) in zip(
                    common_ids,
                    labels_c,
                    labels_aug,
                    residual,
                    flow_raw,
                ):

                    assignment_rows.append({
                        "target_row_id": row_id,
                        "sample_seed": seed,
                        "overlap_policy": policy,
                        "k": k,
                        "cluster_C": int(label_c),
                        "cluster_C_plus_residual": int(label_aug),
                        "residual_log1p": float(res),
                        "flow_iat_min_raw": float(flow),
                    })

                # ------------------------------------------------
                # Save cluster profiles
                # ------------------------------------------------

                for method, labels in (
                    ("C", labels_c),
                    ("C_plus_residual", labels_aug),
                ):

                    for cluster in np.unique(labels):

                        mask = labels == cluster

                        profile_rows.append({
                            "sample_seed": seed,
                            "overlap_policy": policy,
                            "k": k,
                            "method": method,
                            "cluster": int(cluster),
                            "n_samples": int(mask.sum()),
                            "cluster_fraction": float(mask.mean()),
                            "median_residual": float(
                                np.median(residual[mask])
                            ),
                            "median_absolute_residual": float(
                                np.median(np.abs(residual[mask]))
                            ),
                            "median_flow_iat_min": float(
                                np.median(flow_raw[mask])
                            ),
                            "median_flow_iat_min_log1p": float(
                                np.median(
                                    np.log1p(flow_raw[mask])
                                )
                            ),
                        })

    # ========================================================
    # BUILD OUTPUT TABLES
    # ========================================================

    comparison = pd.DataFrame(comparison_rows)

    assignments_out = pd.DataFrame(
        assignment_rows
    )

    profiles_out = pd.DataFrame(
        profile_rows
    )

    if comparison.empty:
        raise ValueError(
            "No clustering comparison results were generated"
        )

    # --------------------------------------------------------
    # Multiple-testing correction
    # --------------------------------------------------------

    comparison["residual_q_C"] = benjamini_hochberg(
        comparison["residual_kw_p_C"].to_numpy()
    )

    comparison["residual_q_augmented"] = benjamini_hochberg(
        comparison["residual_kw_p_augmented"].to_numpy()
    )

    comparison["flow_iat_q_C"] = benjamini_hochberg(
        comparison["flow_iat_kw_p_C"].to_numpy()
    )

    comparison["flow_iat_q_augmented"] = benjamini_hochberg(
        comparison["flow_iat_kw_p_augmented"].to_numpy()
    )

    # ========================================================
    # SAVE OUTPUTS
    # ========================================================

    OUTPUT_DIR_RESIDUAL.mkdir(
        parents=True,
        exist_ok=True,
    )

    comparison.to_csv(
        COMPARISON_FILE,
        index=False,
        mode="x",
    )

    assignments_out.to_csv(
        ASSIGNMENT_FILE,
        index=False,
        mode="x",
    )

    profiles_out.to_csv(
        PROFILE_FILE,
        index=False,
        mode="x",
    )

    # ========================================================
    # SUMMARY
    # ========================================================

    print("\nRESIDUAL CLUSTERING EXPERIMENT COMPLETED")

    print("\nMean results by k:")

    summary = comparison.groupby("k").agg(
        mean_ari=(
            "ari_C_vs_C_plus_residual",
            "mean",
        ),
        mean_silhouette_C=(
            "silhouette_C",
            "mean",
        ),
        mean_silhouette_augmented=(
            "silhouette_C_plus_residual",
            "mean",
        ),
        mean_residual_effect_C=(
            "residual_kw_effect_C",
            "mean",
        ),
        mean_residual_effect_augmented=(
            "residual_kw_effect_augmented",
            "mean",
        ),
        mean_flow_effect_C=(
            "flow_iat_kw_effect_C",
            "mean",
        ),
        mean_flow_effect_augmented=(
            "flow_iat_kw_effect_augmented",
            "mean",
        ),
    )

    print(summary.to_string())

    print("\nCreated files:")
    print(COMPARISON_FILE)
    print(ASSIGNMENT_FILE)
    print(PROFILE_FILE)


if __name__ == "__main__":
    run()
