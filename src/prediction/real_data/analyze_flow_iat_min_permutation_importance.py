
from __future__ import annotations

import numpy as np
import pandas as pd

from sklearn.ensemble import ExtraTreesClassifier
from sklearn.inspection import permutation_importance
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold

from evaluate_tcp_sampling_stability import SAMPLE_SEEDS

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

from analyze_infiltration_fp_clusters import (
    RANDOM_STATE,
    CLUSTER_SCALE_CLIP,
)


# ---------------------------------------------------------
# Output
# ---------------------------------------------------------

PERMUTATION_OUTPUT_DIR = (
    OUTPUT_DIR.parent
    / "fp_cluster_flow_iat_permutation_importance"
)

FOLD_IMPORTANCE_FILE = (
    PERMUTATION_OUTPUT_DIR
    / "permutation_importance_folds.csv"
)

SUMMARY_FILE = (
    PERMUTATION_OUTPUT_DIR
    / "permutation_importance_summary.csv"
)


# ---------------------------------------------------------
# Configuration
# ---------------------------------------------------------

THRESHOLD = 1000.0

N_SPLITS = 5

N_REPEATS = 10

N_ESTIMATORS = 500

MIN_SAMPLES_LEAF = 2

MODEL_MAX_FEATURES = 1.0


# ---------------------------------------------------------
# Feature exclusions: variant C
# ---------------------------------------------------------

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

EXCLUDED_FEATURES_C = (
    DIRECTION_FEATURES | OTHER_IAT_FEATURES
)


# ---------------------------------------------------------
# Model
# ---------------------------------------------------------

def make_model():

    return ExtraTreesClassifier(
        n_estimators=N_ESTIMATORS,
        min_samples_leaf=MIN_SAMPLES_LEAF,
        max_features=MODEL_MAX_FEATURES,
        class_weight="balanced",
        random_state=RANDOM_STATE,
        n_jobs=-1,
    )


# ---------------------------------------------------------
# Main experiment
# ---------------------------------------------------------

def run():

    output_files = (
        FOLD_IMPORTANCE_FILE,
        SUMMARY_FILE,
    )

    if any(path.exists() for path in output_files):
        raise FileExistsError(
            "Permutation-importance output already exists. "
            "Refusing to overwrite."
        )

    input_files = (
        ASSIGNMENTS_FILE,
        PROFILES_FILE,
    )

    missing = [
        path
        for path in input_files
        if not path.is_file()
    ]

    if missing:
        raise FileNotFoundError(
            "Required input files not found: "
            + ", ".join(
                str(path) for path in missing
            )
        )

    assignments = pd.read_csv(
        ASSIGNMENTS_FILE
    )

    profiles = pd.read_csv(
        PROFILES_FILE
    )

    importance_results = []

    for seed in SAMPLE_SEEDS:

        print(f"\n{'=' * 70}")
        print(f"SEED {seed}")
        print(f"{'=' * 70}")

        source_features, _, scaler = (
            load_source_scaler(seed)
        )

        feature_positions = {
            name: i
            for i, name in enumerate(
                source_features
            )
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
                baseline["target_row_id"].isin(
                    ablation_ids
                ),
                "target_row_id",
            ].tolist()

            if len(common_ids) < N_SPLITS:
                print(
                    f"Skipping: only "
                    f"{len(common_ids)} common FPs"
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

            ablation_set = set(
                ablation_features
            )

            common_features = [
                feature
                for feature in baseline_features
                if feature in ablation_set
                and feature != REMOVED_FEATURE
            ]

            if REMOVED_FEATURE not in baseline_features:
                raise ValueError(
                    f"{REMOVED_FEATURE} unavailable: "
                    f"seed={seed}, policy={policy}"
                )

            control_features = [
                feature
                for feature in common_features
                if feature not in EXCLUDED_FEATURES_C
            ]

            if not control_features:
                raise ValueError(
                    f"No usable C features: "
                    f"seed={seed}, policy={policy}"
                )

            missing_features = [
                feature
                for feature in control_features
                if feature not in feature_positions
            ]

            if missing_features:
                raise ValueError(
                    "Missing source features: "
                    + ", ".join(missing_features)
                )

            rows = (
                baseline
                .set_index("target_row_id")
                .loc[common_ids]
            )

            X_raw = rows[
                source_features
            ].to_numpy(dtype=float)

            if not np.isfinite(X_raw).all():
                raise ValueError(
                    f"Non-finite input data: "
                    f"seed={seed}, policy={policy}"
                )

            # Reuse source-train-fitted scaler.
            X_scaled = scaler.transform(
                X_raw
            )

            if not np.isfinite(X_scaled).all():
                raise ValueError(
                    f"Non-finite scaled data: "
                    f"seed={seed}, policy={policy}"
                )

            control_indices = [
                feature_positions[feature]
                for feature in control_features
            ]

            X_control = np.clip(
                X_scaled[:, control_indices],
                -CLUSTER_SCALE_CLIP,
                CLUSTER_SCALE_CLIP,
            )

            flow_iat_min_raw = rows[
                REMOVED_FEATURE
            ].to_numpy(dtype=float)

            if (
                not np.isfinite(flow_iat_min_raw).all()
                or (flow_iat_min_raw < 0).any()
            ):
                raise ValueError(
                    "Flow IAT Min contains invalid values"
                )

            # 0 = Flow IAT Min <= 1000.
            # 1 = Flow IAT Min > 1000.
            y = (
                flow_iat_min_raw > THRESHOLD
            ).astype(int)

            class_counts = np.bincount(
                y,
                minlength=2,
            )

            if class_counts.min() < N_SPLITS:
                raise ValueError(
                    "Insufficient samples for "
                    "stratified CV: "
                    f"seed={seed}, policy={policy}, "
                    f"class_counts={class_counts.tolist()}"
                )

            print(
                f"C features: {len(control_features)}; "
                f"common FPs: {len(rows)}; "
                f"class 0: {class_counts[0]}; "
                f"class 1: {class_counts[1]}"
            )

            cv = StratifiedKFold(
                n_splits=N_SPLITS,
                shuffle=True,
                random_state=RANDOM_STATE,
            )

            for fold_number, (
                train_indices,
                validation_indices,
            ) in enumerate(
                cv.split(X_control, y),
                start=1,
            ):

                X_train = X_control[
                    train_indices
                ]

                X_validation = X_control[
                    validation_indices
                ]

                y_train = y[
                    train_indices
                ]

                y_validation = y[
                    validation_indices
                ]

                if np.unique(y_validation).size != 2:
                    raise ValueError(
                        "Validation fold does not contain "
                        "both classes: "
                        f"seed={seed}, policy={policy}, "
                        f"fold={fold_number}"
                    )

                model = make_model()

                model.fit(
                    X_train,
                    y_train,
                )

                baseline_probabilities = (
                    model.predict_proba(
                        X_validation
                    )[:, 1]
                )

                baseline_auc = roc_auc_score(
                    y_validation,
                    baseline_probabilities,
                )

                # Permute each feature only in the
                # held-out validation fold.
                permutation = permutation_importance(
                    estimator=model,
                    X=X_validation,
                    y=y_validation,
                    scoring="roc_auc",
                    n_repeats=N_REPEATS,
                    random_state=(
                        RANDOM_STATE
                        + int(seed)
                        + fold_number
                    ),
                    n_jobs=1,
                )

                fold_importances = (
                    permutation.importances_mean
                )

                fold_importance_std = (
                    permutation.importances_std
                )

                # Higher importance = larger ROC AUC drop.
                feature_ranks = (
                    pd.Series(
                        fold_importances,
                        index=control_features,
                    )
                    .rank(
                        ascending=False,
                        method="average",
                    )
                )

                print(
                    f"Fold {fold_number}/{N_SPLITS}: "
                    f"validation n={len(y_validation)}; "
                    f"ROC AUC={baseline_auc:.4f}"
                )

                for feature_index, feature in enumerate(
                    control_features
                ):

                    importance_results.append({
                        "sample_seed": seed,
                        "overlap_policy": policy,
                        "fold": fold_number,
                        "threshold": THRESHOLD,
                        "target": "Flow IAT Min > 1000",
                        "model": "extra_trees",
                        "feature": feature,
                        "baseline_roc_auc": float(
                            baseline_auc
                        ),
                        "importance_mean": float(
                            fold_importances[
                                feature_index
                            ]
                        ),
                        "importance_std": float(
                            fold_importance_std[
                                feature_index
                            ]
                        ),
                        "rank": float(
                            feature_ranks.loc[feature]
                        ),
                        "n_train": len(y_train),
                        "n_validation": len(
                            y_validation
                        ),
                        "n_control_features": len(
                            control_features
                        ),
                        "n_permutation_repeats": N_REPEATS,
                    })

    if not importance_results:
        raise RuntimeError(
            "No permutation-importance results produced"
        )

    fold_df = pd.DataFrame(
        importance_results
    )

    summary_df = (
        fold_df
        .groupby("feature")
        .agg(
            n_evaluations=(
                "importance_mean",
                "count",
            ),
            mean_importance=(
                "importance_mean",
                "mean",
            ),
            std_importance=(
                "importance_mean",
                "std",
            ),
            median_importance=(
                "importance_mean",
                "median",
            ),
            mean_permutation_std=(
                "importance_std",
                "mean",
            ),
            mean_rank=(
                "rank",
                "mean",
            ),
            median_rank=(
                "rank",
                "median",
            ),
            positive_importance_fraction=(
                "importance_mean",
                lambda values: float(
                    (values > 0).mean()
                ),
            ),
            mean_baseline_roc_auc=(
                "baseline_roc_auc",
                "mean",
            ),
        )
        .reset_index()
        .sort_values(
            [
                "mean_importance",
                "positive_importance_fraction",
            ],
            ascending=False,
        )
        .reset_index(drop=True)
    )

    summary_df.insert(
        0,
        "overall_rank",
        np.arange(1, len(summary_df) + 1),
    )

    PERMUTATION_OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    outputs = (
        (FOLD_IMPORTANCE_FILE, fold_df),
        (SUMMARY_FILE, summary_df),
    )

    for output_path, dataframe in outputs:

        dataframe.to_csv(
            output_path,
            index=False,
            mode="x",
        )

        print(f"\nCreated: {output_path}")

    print(
        "\nPERMUTATION-IMPORTANCE EXPERIMENT COMPLETED"
    )

    print("\nFeature importance summary:")

    print(
        summary_df.to_string(index=False)
    )


if __name__ == "__main__":
    run()
