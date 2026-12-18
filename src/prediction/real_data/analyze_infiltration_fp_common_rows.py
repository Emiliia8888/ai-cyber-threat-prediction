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
    / "fp_cluster_common_rows"
)

ASSIGNMENTS_FILE = INPUT_DIR / "fp_cluster_assignments.csv"
PROFILES_FILE = INPUT_DIR / "fp_cluster_profiles.csv"

OUTPUT_FILE = OUTPUT_DIR / "common_rows_ari_results.csv"
SUMMARY_FILE = OUTPUT_DIR / "common_rows_ari_summary.csv"

BASELINE = "baseline_all_76"
ABLATION = "without_flow_iat_min"
REMOVED_FEATURE = "Flow IAT Min"

OVERLAP_POLICIES = ["overlap_kept", "overlap_removed"]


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

    return list(source_X.columns), imputer, scaler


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


def get_usable_features(
    profiles: pd.DataFrame,
    seed: int,
    variant: str,
    overlap_policy: str,
) -> list[str]:
    selected = profiles.loc[
        (profiles["source"] == SOURCE_NAME)
        & (profiles["target"] == TARGET_NAME)
        & (profiles["sample_seed"] == seed)
        & (profiles["feature_variant"] == variant)
        & (profiles["overlap_policy"] == overlap_policy)
    ]

    return list(dict.fromkeys(selected["feature"].dropna().tolist()))


def run_experiment():
    if OUTPUT_FILE.exists() or SUMMARY_FILE.exists():
        raise FileExistsError(
            "Output file already exists. Refusing to overwrite: "
            f"{OUTPUT_FILE} or {SUMMARY_FILE}"
        )

    if not ASSIGNMENTS_FILE.exists():
        raise FileNotFoundError(ASSIGNMENTS_FILE)

    if not PROFILES_FILE.exists():
        raise FileNotFoundError(PROFILES_FILE)

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    assignments = pd.read_csv(ASSIGNMENTS_FILE)
    profiles = pd.read_csv(PROFILES_FILE)

    results = []

    feature_columns = [
        column
        for column in assignments.columns
        if column not in {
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
    ]

    for seed in SAMPLE_SEEDS:
        print(f"\n{'=' * 80}")
        print(f"SEED {seed}")
        print("=" * 80)

        source_features, imputer, scaler = load_source_scaler(seed)

        if feature_columns != source_features:
            missing = set(source_features) - set(feature_columns)
            extra = set(feature_columns) - set(source_features)

            if missing or extra:
                raise ValueError(
                    f"Assignment/source feature mismatch. "
                    f"Missing={missing}, extra={extra}"
                )

        for policy in OVERLAP_POLICIES:
            print(f"\nPolicy: {policy}")

            baseline = get_variant_rows(
                assignments, seed, BASELINE, policy
            )
            ablation = get_variant_rows(
                assignments, seed, ABLATION, policy
            )

            baseline_ids = set(baseline["target_row_id"])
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

            common_features = [
                feature
                for feature in baseline_features
                if feature in set(ablation_features)
                and feature != REMOVED_FEATURE
            ]

            if REMOVED_FEATURE not in baseline_features:
                raise ValueError(
                    f"{REMOVED_FEATURE} is not usable in baseline "
                    f"for seed={seed}, policy={policy}"
                )

            if len(common_features) < 2:
                raise ValueError(
                    f"Not enough common features: seed={seed}, "
                    f"policy={policy}"
                )

            baseline_common = (
                baseline.set_index("target_row_id")
                .loc[common_ids]
            )

            # Use baseline rows as the single source of feature values
            # for both variants, including Flow IAT Min.
            X_raw = baseline_common[source_features].to_numpy(
                dtype=float
            )

            if not np.isfinite(X_raw).all():
                raise ValueError(
                    f"Non-finite assignment values for seed={seed}, "
                    f"policy={policy}"
                )

            # The assignments contain source-imputed target values.
            # Reuse the original source-train-fitted RobustScaler.
            X_scaled_all = scaler.transform(X_raw)

            feature_positions = {
                name: index
                for index, name in enumerate(source_features)
            }

            baseline_names = common_features + [REMOVED_FEATURE]
            ablation_names = common_features

            baseline_indices = [
                feature_positions[name] for name in baseline_names
            ]
            ablation_indices = [
                feature_positions[name] for name in ablation_names
            ]

            X_baseline = np.clip(
                X_scaled_all[:, baseline_indices],
                -CLUSTER_SCALE_CLIP,
                CLUSTER_SCALE_CLIP,
            )

            X_ablation = np.clip(
                X_scaled_all[:, ablation_indices],
                -CLUSTER_SCALE_CLIP,
                CLUSTER_SCALE_CLIP,
            )

            print(f"Baseline FP: {len(baseline)}")
            print(f"Ablation FP: {len(ablation)}")
            print(f"Common FP: {len(common_ids)}")
            print(f"Common features: {len(common_features)}")
            print(f"Baseline features: {len(baseline_names)}")
            print(f"Ablation features: {len(ablation_names)}")

            for k in CLUSTER_CANDIDATES:
                if k >= len(common_ids):
                    continue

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

                labels_baseline = model_baseline.fit_predict(
                    X_baseline
                )
                labels_ablation = model_ablation.fit_predict(
                    X_ablation
                )

                if (
                    len(np.unique(labels_baseline)) < 2
                    or len(np.unique(labels_ablation)) < 2
                ):
                    continue

                ari = adjusted_rand_score(
                    labels_baseline,
                    labels_ablation,
                )

                silhouette_baseline = silhouette_score(
                    X_baseline,
                    labels_baseline,
                    sample_size=min(2000, len(common_ids)),
                    random_state=RANDOM_STATE,
                )

                silhouette_ablation = silhouette_score(
                    X_ablation,
                    labels_ablation,
                    sample_size=min(2000, len(common_ids)),
                    random_state=RANDOM_STATE,
                )

                results.append({
                    "sample_seed": seed,
                    "overlap_policy": policy,
                    "n_baseline_fp": len(baseline),
                    "n_ablation_fp": len(ablation),
                    "n_common_fp": len(common_ids),
                    "n_common_features": len(common_features),
                    "n_baseline_features": len(baseline_names),
                    "n_ablation_features": len(ablation_names),
                    "k": k,
                    "ari": ari,
                    "silhouette_baseline": silhouette_baseline,
                    "silhouette_ablation": silhouette_ablation,
                    "silhouette_difference": (
                        silhouette_ablation - silhouette_baseline
                    ),
                })

                print(
                    f"k={k}: ARI={ari:.6f}, "
                    f"silhouette baseline={silhouette_baseline:.6f}, "
                    f"ablation={silhouette_ablation:.6f}"
                )

    if not results:
        raise RuntimeError("No valid paired clustering results.")

    results_df = pd.DataFrame(results)
    results_df.to_csv(OUTPUT_FILE, index=False, mode="x")

    summary = (
        results_df.groupby("k")
        .agg(
            n_runs=("ari", "count"),
            ari_mean=("ari", "mean"),
            ari_std=("ari", "std"),
            ari_min=("ari", "min"),
            ari_max=("ari", "max"),
            silhouette_difference_mean=(
                "silhouette_difference", "mean"
            ),
        )
        .reset_index()
    )

    summary.to_csv(SUMMARY_FILE, index=False, mode="x")

    print("\n" + "=" * 80)
    print("CONTROLLED COMMON-ROWS EXPERIMENT COMPLETED")
    print("=" * 80)
    print(f"Detailed results: {OUTPUT_FILE}")
    print(f"Summary: {SUMMARY_FILE}")
    print("\nResults:")
    print(results_df.to_string(index=False))
    print("\nSummary:")
    print(summary.to_string(index=False))


if __name__ == "__main__":
    run_experiment()
