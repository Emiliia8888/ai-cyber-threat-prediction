
from __future__ import annotations

import numpy as np
import pandas as pd

from sklearn.ensemble import ExtraTreesClassifier
from sklearn.metrics import (
    balanced_accuracy_score,
    roc_auc_score,
)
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

ABLATION_OUTPUT_DIR = (
    OUTPUT_DIR.parent
    / "fp_cluster_flow_iat_group_ablation"
)

FOLD_RESULTS_FILE = (
    ABLATION_OUTPUT_DIR
    / "group_ablation_folds.csv"
)

SUMMARY_FILE = (
    ABLATION_OUTPUT_DIR
    / "group_ablation_summary.csv"
)


# ---------------------------------------------------------
# Configuration
# ---------------------------------------------------------

THRESHOLD = 1000.0

N_SPLITS = 5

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
# Feature groups
# ---------------------------------------------------------

FEATURE_GROUPS = {
    "tcp_flags": {
        "ECE Flag Count",
        "RST Flag Count",
        "PSH Flag Count",
        "CWE Flag Count",
        "URG Flag Count",
        "SYN Flag Count",
        "ACK Flag Count",
    },

    "idle": {
        "Idle Min",
        "Idle Mean",
        "Idle Max",
        "Idle Std",
    },

    "active": {
        "Active Min",
        "Active Mean",
        "Active Max",
        "Active Std",
    },

    "packet_rates": {
        "Flow Packets/s",
        "Flow Bytes/s",
    },
}


# ---------------------------------------------------------
# Ablation variants
# ---------------------------------------------------------

ABLATION_VARIANTS = {
    "full_control": set(),

    "without_tcp_flags": (
        FEATURE_GROUPS["tcp_flags"]
    ),

    "without_idle": (
        FEATURE_GROUPS["idle"]
    ),

    "without_active": (
        FEATURE_GROUPS["active"]
    ),

    "without_packet_rates": (
        FEATURE_GROUPS["packet_rates"]
    ),

    "without_tcp_flags_and_idle": (
        FEATURE_GROUPS["tcp_flags"]
        | FEATURE_GROUPS["idle"]
    ),
}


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
        FOLD_RESULTS_FILE,
        SUMMARY_FILE,
    )

    if any(path.exists() for path in output_files):
        raise FileExistsError(
            "Group-ablation output already exists. "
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

    results = []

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

            # Same folds for every ablation variant.
            cv = StratifiedKFold(
                n_splits=N_SPLITS,
                shuffle=True,
                random_state=RANDOM_STATE,
            )

            splits = list(
                cv.split(X_control, y)
            )

            for variant, removed_features in (
                ABLATION_VARIANTS.items()
            ):

                selected_features = [
                    feature
                    for feature in control_features
                    if feature not in removed_features
                ]

                if not selected_features:
                    raise ValueError(
                        f"No features left for {variant}"
                    )

                selected_indices = [
                    control_features.index(feature)
                    for feature in selected_features
                ]

                X_variant = X_control[
                    :, selected_indices
                ]

                print(
                    f"\nVariant: {variant}; "
                    f"features={len(selected_features)}"
                )

                for fold_number, (
                    train_indices,
                    validation_indices,
                ) in enumerate(
                    splits,
                    start=1,
                ):

                    X_train = X_variant[
                        train_indices
                    ]

                    X_validation = X_variant[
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
                            "Validation fold does not "
                            "contain both classes: "
                            f"seed={seed}, policy={policy}, "
                            f"fold={fold_number}"
                        )

                    model = make_model()

                    model.fit(
                        X_train,
                        y_train,
                    )

                    probabilities = (
                        model.predict_proba(
                            X_validation
                        )[:, 1]
                    )

                    predictions = (
                        model.predict(
                            X_validation
                        )
                    )

                    roc_auc = roc_auc_score(
                        y_validation,
                        probabilities,
                    )

                    balanced_accuracy = (
                        balanced_accuracy_score(
                            y_validation,
                            predictions,
                        )
                    )

                    results.append({
                        "sample_seed": seed,
                        "overlap_policy": policy,
                        "variant": variant,
                        "removed_group": variant,
                        "fold": fold_number,
                        "threshold": THRESHOLD,
                        "target": "Flow IAT Min > 1000",
                        "model": "extra_trees",
                        "roc_auc": float(roc_auc),
                        "balanced_accuracy": float(
                            balanced_accuracy
                        ),
                        "n_train": len(train_indices),
                        "n_validation": len(
                            validation_indices
                        ),
                        "n_features": len(
                            selected_features
                        ),
                        "n_class_0": int(
                            class_counts[0]
                        ),
                        "n_class_1": int(
                            class_counts[1]
                        ),
                    })

                    print(
                        f"  Fold {fold_number}/{N_SPLITS}: "
                        f"ROC AUC={roc_auc:.4f}; "
                        f"BA={balanced_accuracy:.4f}"
                    )

    if not results:
        raise RuntimeError(
            "No group-ablation results produced"
        )

    fold_df = pd.DataFrame(results)

    # -----------------------------------------------------
    # Paired fold-level comparison with full_control
    # -----------------------------------------------------

    baseline_df = (
        fold_df[
            fold_df["variant"] == "full_control"
        ][
            [
                "sample_seed",
                "overlap_policy",
                "fold",
                "roc_auc",
                "balanced_accuracy",
            ]
        ]
        .rename(columns={
            "roc_auc": "full_roc_auc",
            "balanced_accuracy": "full_balanced_accuracy",
        })
    )

    fold_df = fold_df.merge(
        baseline_df,
        on=[
            "sample_seed",
            "overlap_policy",
            "fold",
        ],
        how="left",
        validate="many_to_one",
    )

    fold_df["delta_roc_auc"] = (
        fold_df["roc_auc"]
        - fold_df["full_roc_auc"]
    )

    fold_df["delta_balanced_accuracy"] = (
        fold_df["balanced_accuracy"]
        - fold_df["full_balanced_accuracy"]
    )

    # -----------------------------------------------------
    # Summary
    # -----------------------------------------------------

    summary_df = (
        fold_df
        .groupby("variant")
        .agg(
            n_evaluations=("roc_auc", "count"),
            n_features_mean=("n_features", "mean"),
            mean_roc_auc=("roc_auc", "mean"),
            std_roc_auc=("roc_auc", "std"),
            median_roc_auc=("roc_auc", "median"),
            mean_balanced_accuracy=(
                "balanced_accuracy",
                "mean",
            ),
            std_balanced_accuracy=(
                "balanced_accuracy",
                "std",
            ),
            median_balanced_accuracy=(
                "balanced_accuracy",
                "median",
            ),
            mean_delta_roc_auc=(
                "delta_roc_auc",
                "mean",
            ),
            mean_delta_balanced_accuracy=(
                "delta_balanced_accuracy",
                "mean",
            ),
        )
        .reset_index()
    )

    summary_df = summary_df.sort_values(
        "mean_roc_auc",
        ascending=False,
    ).reset_index(drop=True)

    ABLATION_OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    outputs = (
        (FOLD_RESULTS_FILE, fold_df),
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
        "\nGROUP-ABLATION EXPERIMENT COMPLETED"
    )

    print("\nGroup-ablation summary:")

    print(
        summary_df.to_string(index=False)
    )


if __name__ == "__main__":
    run()
