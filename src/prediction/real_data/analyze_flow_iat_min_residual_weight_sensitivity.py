
from __future__ import annotations

import numpy as np
import pandas as pd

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

WEIGHTS = [1.0, 2.0, 5.0, 10.0]

CONDITIONAL_DIR = (
    OUTPUT_DIR.parent / "fp_cluster_flow_iat_conditional_information"
)

PREDICTIONS_FILE = (
    CONDITIONAL_DIR / "conditional_oof_predictions.csv"
)

OUTPUT_DIR_WEIGHT = (
    OUTPUT_DIR.parent / "fp_cluster_flow_iat_residual_weight_sensitivity"
)

COMPARISON_FILE = (
    OUTPUT_DIR_WEIGHT / "residual_weight_sensitivity.csv"
)


# ============================================================
# HELPERS
# ============================================================

def fit_clusters(X, k):
    model = KMeans(
        n_clusters=k,
        random_state=RANDOM_STATE,
        n_init=20,
    )

    labels = model.fit_predict(X)

    if len(np.unique(labels)) < 2:
        raise ValueError(f"Invalid clustering for k={k}")

    silhouette = silhouette_score(
        X,
        labels,
        sample_size=min(2000, len(X)),
        random_state=RANDOM_STATE,
    )

    return labels, float(silhouette)


def run():

    if COMPARISON_FILE.exists():
        raise FileExistsError(
            f"Output already exists: {COMPARISON_FILE}"
        )

    for path in (
        ASSIGNMENTS_FILE,
        PROFILES_FILE,
        PREDICTIONS_FILE,
    ):
        if not path.exists():
            raise FileNotFoundError(path)

    assignments = pd.read_csv(ASSIGNMENTS_FILE)
    profiles = pd.read_csv(PROFILES_FILE)
    predictions = pd.read_csv(PREDICTIONS_FILE)

    predictions = predictions.loc[
        predictions["model"] == "extra_trees"
    ].copy()

    if predictions.empty:
        raise ValueError("No ExtraTrees predictions found")

    if predictions.duplicated(
        ["sample_seed", "overlap_policy", "target_row_id"]
    ).any():
        raise ValueError("Duplicate OOF predictions")

    results = []

    for seed in SAMPLE_SEEDS:

        source_features, imputer, scaler = load_source_scaler(seed)

        feature_positions = {
            feature: index
            for index, feature in enumerate(source_features)
        }

        for policy in OVERLAP_POLICIES:

            print(f"\nSeed={seed}, policy={policy}")

            baseline = get_variant_rows(
                assignments, seed, BASELINE, policy
            )

            ablation = get_variant_rows(
                assignments, seed, ABLATION, policy
            )

            baseline_features = get_usable_features(
                profiles, seed, BASELINE, policy
            )

            ablation_features = get_usable_features(
                profiles, seed, ABLATION, policy
            )

            common_features = [
                f for f in baseline_features
                if f in ablation_features and f != REMOVED_FEATURE
            ]

            control_features = [
                f for f in common_features
                if f not in EXCLUDED_FEATURES_C
            ]

            missing_features = [
                f for f in control_features
                if f not in feature_positions
            ]

            if missing_features:
                raise ValueError(
                    f"Missing source features: {missing_features}"
                )

            common_ids = sorted(
                set(baseline["target_row_id"])
                & set(ablation["target_row_id"])
            )

            if len(common_ids) < 20:
                raise ValueError("Too few common rows")

            rows = (
                baseline.set_index("target_row_id")
                .loc[common_ids]
            )

            residual_rows = predictions.loc[
                (predictions["sample_seed"] == seed)
                & (predictions["overlap_policy"] == policy)
            ].set_index("target_row_id")

            missing_ids = set(common_ids) - set(residual_rows.index)

            if missing_ids:
                raise ValueError(
                    f"Missing residual rows: {len(missing_ids)}"
                )

            residual_rows = residual_rows.loc[common_ids]

            if not np.array_equal(
                rows.index.to_numpy(),
                residual_rows.index.to_numpy(),
            ):
                raise ValueError("Row alignment error")

            X_raw = rows[source_features].to_numpy(dtype=float)

            if not np.isfinite(X_raw).all():
                raise ValueError("Non-finite feature values")

            X_imputed = imputer.transform(X_raw)
            X_scaled = scaler.transform(X_imputed)

            indices = [
                feature_positions[f] for f in control_features
            ]

            X_control = np.clip(
                X_scaled[:, indices],
                -CLUSTER_SCALE_CLIP,
                CLUSTER_SCALE_CLIP,
            )

            usable = (
                np.isfinite(X_control).all(axis=0)
                & (np.std(X_control, axis=0) > 1e-12)
            )

            X_control = X_control[:, usable]

            if X_control.shape[1] < 2:
                raise ValueError("Too few usable control features")

            residual = residual_rows[
                "residual_log1p"
            ].to_numpy(dtype=float)

            if not np.isfinite(residual).all():
                raise ValueError("Non-finite residual values")

            residual_scaled = RobustScaler().fit_transform(
                residual.reshape(-1, 1)
            ).ravel()

            residual_scaled = np.clip(
                residual_scaled,
                -CLUSTER_SCALE_CLIP,
                CLUSTER_SCALE_CLIP,
            )

            print(
                f"FPs={len(common_ids)}, "
                f"C features={X_control.shape[1]}"
            )

            for k in CLUSTER_CANDIDATES:

                labels_c, silhouette_c = fit_clusters(
                    X_control, k
                )

                for weight in WEIGHTS:

                    X_weighted = np.column_stack([
                        X_control,
                        weight * residual_scaled,
                    ])

                    labels_weighted, silhouette_weighted = (
                        fit_clusters(X_weighted, k)
                    )

                    ari = adjusted_rand_score(
                        labels_c,
                        labels_weighted,
                    )

                    changed_fraction = float(
                        np.mean(labels_c != labels_weighted)
                    )

                    results.append({
                        "sample_seed": seed,
                        "overlap_policy": policy,
                        "k": k,
                        "weight": weight,
                        "n_samples": len(common_ids),
                        "n_control_features": X_control.shape[1],
                        "ari_vs_C": float(ari),
                        "changed_label_fraction": changed_fraction,
                        "silhouette_C": silhouette_c,
                        "silhouette_weighted": silhouette_weighted,
                        "silhouette_difference": (
                            silhouette_weighted - silhouette_c
                        ),
                    })

                    print(
                        f"  k={k}, weight={weight:g}, "
                        f"ARI={ari:.4f}, "
                        f"silhouette={silhouette_weighted:.4f}"
                    )

    comparison = pd.DataFrame(results)

    if comparison.empty:
        raise ValueError("No results generated")

    OUTPUT_DIR_WEIGHT.mkdir(
        parents=True,
        exist_ok=True,
    )

    comparison.to_csv(
        COMPARISON_FILE,
        index=False,
        mode="x",
    )

    print("\nWEIGHT SENSITIVITY EXPERIMENT COMPLETED")

    print("\nMean results by k and weight:")

    summary = comparison.groupby(
        ["k", "weight"]
    ).agg(
        mean_ari=("ari_vs_C", "mean"),
        mean_changed_fraction=("changed_label_fraction", "mean"),
        mean_silhouette_C=("silhouette_C", "mean"),
        mean_silhouette_weighted=("silhouette_weighted", "mean"),
        mean_silhouette_difference=("silhouette_difference", "mean"),
    )

    print(summary.to_string())

    print("\nCreated:")
    print(COMPARISON_FILE)


if __name__ == "__main__":
    run()
