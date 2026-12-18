
from __future__ import annotations

import warnings
from pathlib import Path

import numpy as np
import pandas as pd

from scipy.stats import mannwhitneyu
from sklearn.cluster import KMeans
from sklearn.impute import SimpleImputer
from sklearn.metrics import silhouette_score
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import RobustScaler

from evaluate_tcp_sampling_stability import (
    EXCLUDED_COLUMNS,
    FILES,
    SAMPLE_SEEDS,
    load_tcp_sample,
)
from compare_infiltration_feature_engineering import build_models


# ============================================================
# CONFIGURATION
# ============================================================

RANDOM_STATE = 42

CONFIDENT_FP_THRESHOLD = 0.90
CLASSIFICATION_THRESHOLD = 0.50
MIN_FP_FOR_CLUSTERING = 20

CLUSTER_CANDIDATES = [2, 3, 4, 5]

# Clip scaled values to reduce the influence of extreme values.
CLUSTER_SCALE_CLIP = 10.0

VARIANTS = {
    "baseline_all_76": None,
    "without_flow_iat_min": "Flow IAT Min",
}

SOURCE_NAME = "Infil2"
TARGET_NAME = "Infil1"

KEY_FEATURES = [
    "Flow IAT Min",
    "Fwd Packets Length Total",
    "Subflow Fwd Bytes",
    "Avg Fwd Segment Size",
    "Fwd Packet Length Mean",
    "Fwd Act Data Packets",
    "Fwd Packet Length Max",
    "Fwd Packet Length Std",
    "Packet Length Mean",
    "Avg Packet Size",
    "Fwd Seg Size Min",
    "Total Fwd Packets",
    "Total Backward Packets",
    "Fwd Packets/s",
    "Flow Duration",
    "Flow IAT Mean",
    "Bwd IAT Mean",
    "Active Mean",
    "Idle Std",
    "Down/Up Ratio",
]

PROJECT_ROOT = Path(__file__).resolve().parents[3]

OUTPUT_DIR = (
    PROJECT_ROOT
    / "reports"
    / "behavior_relabeling_v2"
    / "fp_cluster_analysis"
)

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

ABLATION_OUTPUT_DIR = (
    PROJECT_ROOT
    / "reports"
    / "behavior_relabeling_v2"
    / "fp_cluster_analysis_overlap_ablation"
)
ABLATION_OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


# ============================================================
# DATA HELPERS
# ============================================================

def resolve_path(value) -> Path:
    if isinstance(value, dict):
        for key in ("path", "file", "filepath"):
            if key in value:
                value = value[key]
                break

    path = Path(value).expanduser()

    if not path.is_absolute():
        path = Path.home() / path

    if not path.exists():
        raise FileNotFoundError(f"Dataset not found: {path}")

    return path


def get_scenario_path(scenario: str) -> Path:
    if scenario not in FILES:
        raise KeyError(
            f"{scenario!r} not found in FILES. "
            f"Available: {list(FILES.keys())}"
        )

    return resolve_path(FILES[scenario])


def remove_exact_overlaps(
    source_X: pd.DataFrame,
    target_X: pd.DataFrame,
    target_y: np.ndarray,
    target_row_ids: np.ndarray,
):
    source_hashes = set(
        pd.util.hash_pandas_object(
            source_X,
            index=False,
        ).to_numpy()
    )

    target_hashes = pd.util.hash_pandas_object(
        target_X,
        index=False,
    ).to_numpy()

    keep_mask = np.array(
        [value not in source_hashes for value in target_hashes],
        dtype=bool,
    )

    return (
        target_X.loc[keep_mask].reset_index(drop=True),
        target_y[keep_mask],
        target_row_ids[keep_mask],
        int((~keep_mask).sum()),
    )


def get_positive_class_index(model) -> int:
    classes = list(model.classes_)

    if 1 not in classes:
        raise ValueError(
            f"Positive class 1 not found: {classes}"
        )

    return classes.index(1)


# ============================================================
# DISTRIBUTION ANALYSIS
# ============================================================

def calculate_distribution_stats(
    values: np.ndarray,
) -> dict:
    values = np.asarray(values, dtype=float)
    values = values[np.isfinite(values)]

    if len(values) == 0:
        return {
            "n": 0,
            "mean": np.nan,
            "std": np.nan,
            "min": np.nan,
            "p25": np.nan,
            "median": np.nan,
            "p75": np.nan,
            "p95": np.nan,
            "max": np.nan,
        }

    return {
        "n": len(values),
        "mean": float(np.mean(values)),
        "std": float(np.std(values)),
        "min": float(np.min(values)),
        "p25": float(np.percentile(values, 25)),
        "median": float(np.median(values)),
        "p75": float(np.percentile(values, 75)),
        "p95": float(np.percentile(values, 95)),
        "max": float(np.max(values)),
    }


def compare_distributions(
    fp_values: np.ndarray,
    control_values: np.ndarray,
):
    fp_values = np.asarray(fp_values, dtype=float)
    control_values = np.asarray(control_values, dtype=float)

    fp_values = fp_values[np.isfinite(fp_values)]
    control_values = control_values[np.isfinite(control_values)]

    if len(fp_values) < 5 or len(control_values) < 5:
        return np.nan, np.nan

    try:
        result = mannwhitneyu(
            fp_values,
            control_values,
            alternative="two-sided",
        )

        cliffs_delta = (
            2.0 * result.statistic
            / (len(fp_values) * len(control_values))
        ) - 1.0

        return float(cliffs_delta), float(result.pvalue)

    except ValueError:
        return np.nan, np.nan


# ============================================================
# CORRELATION ANALYSIS
# ============================================================

def calculate_correlations(
    X: pd.DataFrame,
    mask: np.ndarray,
    source: str,
    target: str,
    variant: str,
    seed: int,
    group_name: str,
) -> list[dict]:

    available = [
        feature
        for feature in KEY_FEATURES
        if feature in X.columns
    ]

    if len(available) < 2 or int(mask.sum()) < 10:
        return []

    selected = X.loc[mask, available]

    corr = selected.corr(method="spearman")

    rows = []

    for i, feature_a in enumerate(available):
        for feature_b in available[i + 1:]:
            value = corr.loc[feature_a, feature_b]

            rows.append({
                "source": source,
                "target": target,
                "variant": variant,
                "sample_seed": seed,
                "group": group_name,
                "feature_a": feature_a,
                "feature_b": feature_b,
                "spearman_correlation": float(value),
            })

    return rows


# ============================================================
# CLUSTERING
# ============================================================

def cluster_confident_fps(
    X_scaled: np.ndarray,
    X_raw: np.ndarray,
    fp_mask: np.ndarray,
    feature_names: list[str],
    source: str,
    target: str,
    variant: str,
    seed: int,
    target_row_ids: np.ndarray,
):
    if len(target_row_ids) != len(fp_mask):
        raise ValueError(
            "target_row_ids and fp_mask must have the same length."
        )

    fp_positions = np.flatnonzero(fp_mask)
    fp_row_ids = target_row_ids[fp_positions]

    if len(fp_positions) < MIN_FP_FOR_CLUSTERING:
        warnings.warn(
            f"Only {len(fp_positions)} confident FPs; "
            "clustering skipped."
        )
        return [], [], [], {}

    # Keep both representations:
    # scaled values for clustering, raw imputed values for profiles.
    X_fp_raw = X_raw[fp_positions]
    X_fp_scaled = X_scaled[fp_positions]

    # Limit the influence of extreme scaled values.
    X_fp = np.clip(
        X_fp_scaled,
        -CLUSTER_SCALE_CLIP,
        CLUSTER_SCALE_CLIP,
    )

    # Remove features that are constant or non-finite
    # in the scaled FP sample.
    finite_mask = np.isfinite(X_fp).all(axis=0)
    variable_mask = np.nanstd(X_fp, axis=0) > 1e-12
    usable_mask = finite_mask & variable_mask

    X_fp = X_fp[:, usable_mask]

    # IMPORTANT:
    # Apply exactly the same feature mask to raw values.
    X_fp_raw = X_fp_raw[:, usable_mask]

    usable_features = [
        feature
        for feature, keep in zip(feature_names, usable_mask)
        if keep
    ]

    if X_fp.shape[1] < 2:
        warnings.warn(
            "Not enough variable features for clustering."
        )
        return [], [], [], {}

    best_model = None
    best_k = None
    best_silhouette = -1.0

    max_k = min(
        max(CLUSTER_CANDIDATES),
        len(X_fp) - 1,
    )

    for k in CLUSTER_CANDIDATES:
        if k > max_k:
            continue

        model = KMeans(
            n_clusters=k,
            random_state=RANDOM_STATE,
            n_init=20,
        )

        labels = model.fit_predict(X_fp)

        if len(np.unique(labels)) < 2:
            continue

        try:
            score = silhouette_score(
                X_fp,
                labels,
                sample_size=min(2000, len(X_fp)),
                random_state=RANDOM_STATE,
            )
        except ValueError:
            continue

        if score > best_silhouette:
            best_silhouette = float(score)
            best_model = model
            best_k = k

    if best_model is None:
        warnings.warn("No valid KMeans clustering found.")
        return [], [], [], {}

    labels = best_model.labels_

    if len(labels) != len(fp_positions):
        raise ValueError(
            "KMeans labels and confident FP positions "
            "have different lengths."
        )

    cluster_rows = []
    profile_rows = []
    assignment_rows = []

    # Preserve original target row IDs and raw feature values
    # for every confident false positive.
    X_fp_all_features = X_raw[fp_positions]

    for fp_idx, cluster_id in enumerate(labels):
        assignment = {
            "source": source,
            "target": target,
            "variant": variant,
            "sample_seed": seed,
            "target_position": int(fp_positions[fp_idx]),
            "target_row_id": int(fp_row_ids[fp_idx]),
            "cluster": int(cluster_id),
        }
        assignment.update(
            dict(zip(feature_names, X_fp_all_features[fp_idx].tolist()))
        )
        assignment_rows.append(assignment)

    for cluster_id in sorted(np.unique(labels)):
        cluster_mask = labels == cluster_id

        # Use RAW imputed values for descriptive profiles.
        cluster_values = X_fp_raw[cluster_mask]

        cluster_rows.append({
            "source": source,
            "target": target,
            "variant": variant,
            "sample_seed": seed,
            "cluster": int(cluster_id),
            "n_samples": int(cluster_mask.sum()),
            "cluster_fraction": float(cluster_mask.mean()),
            "selected_k": int(best_k),
            "silhouette_score": best_silhouette,
        })

        for feature_idx, feature in enumerate(usable_features):
            values = cluster_values[:, feature_idx]
            values = values[np.isfinite(values)]

            if len(values) == 0:
                continue

            profile_rows.append({
                "source": source,
                "target": target,
                "variant": variant,
                "sample_seed": seed,
                "cluster": int(cluster_id),
                "feature": feature,
                "n": int(len(values)),
                "zero_fraction": float(np.mean(values == 0)),
                "median": float(np.median(values)),
                "mean": float(np.mean(values)),
                "std": float(np.std(values)),
                "p25": float(np.percentile(values, 25)),
                "p75": float(np.percentile(values, 75)),
                "p90": float(np.percentile(values, 90)),
                "p95": float(np.percentile(values, 95)),
            })

    metadata = {
        "selected_k": int(best_k),
        "silhouette_score": best_silhouette,
        "n_fp": len(fp_positions),
        "n_features_used": len(usable_features),
    }

    return cluster_rows, profile_rows, assignment_rows, metadata


# ============================================================
# ONE RUN
# ============================================================

def run_one(
    variant_name: str,
    removed_feature: str | None,
    seed: int,
    overlap_policy: str = "overlap_removed",
):
    print("\n" + "=" * 90)
    print(
        f"{SOURCE_NAME} -> {TARGET_NAME} | "
        f"{variant_name} | seed={seed} | policy={overlap_policy}"
    )

    if overlap_policy not in {"overlap_removed", "overlap_kept"}:
        raise ValueError(f"Unknown overlap policy: {overlap_policy}")
    print("=" * 90)

    source_X, source_y = load_tcp_sample(
        get_scenario_path(SOURCE_NAME),
        sample_seed=seed,
    )

    target_X, target_y, target_row_ids = load_tcp_sample(
        get_scenario_path(TARGET_NAME),
        sample_seed=seed,
        return_row_ids=True,
    )

    common_columns = [
        column
        for column in source_X.columns
        if column in target_X.columns
        and column not in EXCLUDED_COLUMNS
    ]

    source_X = source_X[common_columns].copy()
    target_X = target_X[common_columns].copy()

    n_target_before_overlap = len(target_X)

    # Detect exact overlaps using the original common feature set.
    (
        target_X_without_overlaps,
        target_y_without_overlaps,
        target_row_ids_without_overlaps,
        overlap_count,
    ) = remove_exact_overlaps(
        source_X,
        target_X,
        target_y,
        target_row_ids,
    )

    if overlap_policy == "overlap_removed":
        target_X = target_X_without_overlaps
        target_y = target_y_without_overlaps
        target_row_ids = target_row_ids_without_overlaps

    # Apply feature ablation only after overlap detection.
    if removed_feature is not None:
        if removed_feature not in source_X.columns:
            raise KeyError(
                f"{removed_feature!r} not found in feature columns."
            )
        source_X = source_X.drop(columns=[removed_feature])
        target_X = target_X.drop(columns=[removed_feature])

    n_removed_overlaps = (
        overlap_count if overlap_policy == "overlap_removed" else 0
    )

    X_train, _, y_train, _ = train_test_split(
        source_X,
        source_y,
        test_size=0.20,
        random_state=RANDOM_STATE,
        stratify=source_y,
    )

    # Imputation is fitted on source training data only.
    imputer = SimpleImputer(strategy="median")

    X_train_imputed = imputer.fit_transform(X_train)
    X_target_imputed = imputer.transform(target_X)

    # Train the same XGBoost configuration as previous experiments.
    model = build_models()["XGBoost"]

    model.fit(
        X_train_imputed,
        y_train,
    )

    positive_index = get_positive_class_index(model)

    scores = model.predict_proba(
        X_target_imputed
    )[:, positive_index]

    benign_mask = target_y == 0

    fp_mask = (
        benign_mask
        & (scores >= CONFIDENT_FP_THRESHOLD)
    )

    correct_benign_mask = (
        benign_mask
        & (scores < CLASSIFICATION_THRESHOLD)
    )

    fp_count = int(fp_mask.sum())
    control_count = int(correct_benign_mask.sum())
    benign_count = int(benign_mask.sum())

    print(f"Features: {source_X.shape[1]}")
    print(f"Exact overlaps found: {overlap_count}")
    print(f"Overlaps actually removed: {n_removed_overlaps}")
    print(f"Benign target rows: {benign_count}")
    print(f"Confident FPs: {fp_count}")
    print(f"Correct Benign controls: {control_count}")

    # Use source training distribution as scaling reference.
    scaler = RobustScaler()

    X_train_scaled = scaler.fit_transform(X_train_imputed)
    X_target_scaled = scaler.transform(X_target_imputed)

    feature_names = list(source_X.columns)
    result_variant = f"{variant_name}__{overlap_policy}"

    X_target_frame = pd.DataFrame(
        X_target_imputed,
        columns=feature_names,
    )

    metrics = {
        "source": SOURCE_NAME,
        "target": TARGET_NAME,
        "variant": result_variant,
        "feature_variant": variant_name,
        "overlap_policy": overlap_policy,
        "sample_seed": seed,
        "n_target_before_overlap": n_target_before_overlap,
        "n_target": len(target_X),
        "n_benign": benign_count,
        "n_confident_fp": fp_count,
        "n_correct_benign": control_count,
        "confident_fp_rate": (
            fp_count / benign_count
            if benign_count else np.nan
        ),
        "n_exact_overlaps": overlap_count,
        "n_removed_overlaps": n_removed_overlaps,
        "n_features": len(feature_names),
    }

    # --------------------------------------------------------
    # Feature distributions
    # --------------------------------------------------------

    distribution_rows = []

    for feature in KEY_FEATURES:
        if feature not in X_target_frame.columns:
            continue

        fp_values = X_target_frame.loc[
            fp_mask,
            feature,
        ].to_numpy()

        control_values = X_target_frame.loc[
            correct_benign_mask,
            feature,
        ].to_numpy()

        fp_stats = calculate_distribution_stats(fp_values)
        control_stats = calculate_distribution_stats(control_values)

        cliffs_delta, p_value = compare_distributions(
            fp_values,
            control_values,
        )

        distribution_rows.append({
            "source": SOURCE_NAME,
            "target": TARGET_NAME,
            "variant": result_variant,
            "sample_seed": seed,
            "feature": feature,
            **{
                f"fp_{key}": value
                for key, value in fp_stats.items()
            },
            **{
                f"control_{key}": value
                for key, value in control_stats.items()
            },
            "cliffs_delta": cliffs_delta,
            "mannwhitney_p": p_value,
        })

    # --------------------------------------------------------
    # Correlations in FP and control groups
    # --------------------------------------------------------

    correlation_rows = []

    correlation_rows.extend(
        calculate_correlations(
            X_target_frame,
            fp_mask,
            SOURCE_NAME,
            TARGET_NAME,
            result_variant,
            seed,
            "confident_fp",
        )
    )

    correlation_rows.extend(
        calculate_correlations(
            X_target_frame,
            correct_benign_mask,
            SOURCE_NAME,
            TARGET_NAME,
            result_variant,
            seed,
            "correct_benign",
        )
    )

    # --------------------------------------------------------
    # Clustering confident FPs
    # --------------------------------------------------------

    (
        cluster_rows,
        profile_rows,
        assignment_rows,
        cluster_metadata,
    ) = cluster_confident_fps(
        X_scaled=X_target_scaled,
        X_raw=X_target_imputed,
        fp_mask=fp_mask,
        feature_names=feature_names,
        source=SOURCE_NAME,
        target=TARGET_NAME,
        variant=result_variant,
        seed=seed,
        target_row_ids=target_row_ids,
    )

    metrics.update({
        "selected_k": cluster_metadata.get("selected_k", np.nan),
        "silhouette_score": cluster_metadata.get(
            "silhouette_score",
            np.nan,
        ),
        "cluster_features_used": cluster_metadata.get(
            "n_features_used",
            np.nan,
        ),
    })

    if cluster_metadata:
        print(
            "Selected clusters: "
            f"{cluster_metadata['selected_k']}"
        )
        print(
            "Silhouette score: "
            f"{cluster_metadata['silhouette_score']:.4f}"
        )

    for rows in (
        correlation_rows,
        cluster_rows,
        profile_rows,
        assignment_rows,
    ):
        for row in rows:
            row["feature_variant"] = variant_name
            row["overlap_policy"] = overlap_policy

    for row in distribution_rows:
        row["feature_variant"] = variant_name
        row["overlap_policy"] = overlap_policy

    return (
        metrics,
        distribution_rows,
        correlation_rows,
        cluster_rows,
        profile_rows,
        assignment_rows,
    )


# ============================================================
# MAIN
# ============================================================

def main(
    overlap_policies=("overlap_removed", "overlap_kept"),
):
    all_metrics = []
    all_distributions = []
    all_correlations = []
    all_clusters = []
    all_profiles = []
    all_assignments = []

    total_runs = (
        len(VARIANTS) * len(SAMPLE_SEEDS) * len(overlap_policies)
    )
    run_number = 0

    print("\\n" + "=" * 90)
    print("INFILTRATION CONFIDENT FALSE POSITIVE CLUSTER ANALYSIS")
    print("=" * 90)
    print(f"Direction: {SOURCE_NAME} -> {TARGET_NAME}")
    print(f"Seeds: {SAMPLE_SEEDS}")
    print(f"Variants: {list(VARIANTS.keys())}")
    print(f"Overlap policies: {list(overlap_policies)}")
    print(f"Total runs: {total_runs}")
    print(f"Cluster scaled-value clipping: +/-{CLUSTER_SCALE_CLIP}")
    print(f"Output: {ABLATION_OUTPUT_DIR}")

    for overlap_policy in overlap_policies:
        for variant_name, removed_feature in VARIANTS.items():
            for seed in SAMPLE_SEEDS:
                run_number += 1
                print(
                    f"\\nRUN {run_number}/{total_runs} "
                    f"| policy={overlap_policy}"
                )

                (
                    metrics,
                    distributions,
                    correlations,
                    clusters,
                    profiles,
                    assignments,
                ) = run_one(
                    variant_name=variant_name,
                    removed_feature=removed_feature,
                    seed=seed,
                    overlap_policy=overlap_policy,
                )

                all_metrics.append(metrics)
                all_distributions.extend(distributions)
                all_correlations.extend(correlations)
                all_clusters.extend(clusters)
                all_profiles.extend(profiles)
                all_assignments.extend(assignments)

    outputs = {
        "fp_cluster_metrics.csv": pd.DataFrame(all_metrics),
        "fp_feature_distributions.csv": pd.DataFrame(all_distributions),
        "fp_feature_correlations.csv": pd.DataFrame(all_correlations),
        "fp_cluster_sizes.csv": pd.DataFrame(all_clusters),
        "fp_cluster_profiles.csv": pd.DataFrame(all_profiles),
        "fp_cluster_assignments.csv": pd.DataFrame(all_assignments),
    }

    for filename, dataframe in outputs.items():
        output_path = ABLATION_OUTPUT_DIR / filename
        dataframe.to_csv(output_path, index=False)
        print(f"Saved: {output_path}")

    print("\\n" + "=" * 90)
    print("CLUSTER ANALYSIS COMPLETED")
    print("=" * 90)

    metrics_df = outputs["fp_cluster_metrics.csv"]

    if not metrics_df.empty:
        print("\\nRUN SUMMARY:")
        print(
            metrics_df[
                [
                    "variant",
                    "overlap_policy",
                    "sample_seed",
                    "n_target_before_overlap",
                    "n_target",
                    "n_exact_overlaps",
                    "n_removed_overlaps",
                    "n_confident_fp",
                    "confident_fp_rate",
                    "selected_k",
                    "silhouette_score",
                    "cluster_features_used",
                ]
            ].to_string(index=False)
        )

    clusters_df = outputs["fp_cluster_sizes.csv"]

    if not clusters_df.empty:
        print("\\nCLUSTER SIZES:")
        print(
            clusters_df[
                [
                    "variant",
                    "overlap_policy",
                    "sample_seed",
                    "cluster",
                    "n_samples",
                    "cluster_fraction",
                    "selected_k",
                    "silhouette_score",
                ]
            ].to_string(index=False)
        )

    print("\\nAll results are exploratory.")
    print(
        "Cluster labels are local to each run and must not be "
        "compared as if cluster 0 had the same identity across seeds."
    )
    print(
        "Clustering uses clipped scaled features; cluster profiles "
        "use raw imputed feature values."
    )


if __name__ == "__main__":
    main()
