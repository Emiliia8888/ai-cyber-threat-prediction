from __future__ import annotations

import numpy as np
import pandas as pd

from scipy.stats import kruskal

from sklearn.cluster import KMeans
from sklearn.ensemble import ExtraTreesRegressor
from sklearn.dummy import DummyRegressor
from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    median_absolute_error,
    r2_score,
)
from sklearn.model_selection import KFold, cross_val_predict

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


# ---------------------------------------------------------
# Output
# ---------------------------------------------------------

CONDITIONAL_OUTPUT_DIR = (
    OUTPUT_DIR.parent / "fp_cluster_flow_iat_conditional_information"
)

METRICS_FILE = (
    CONDITIONAL_OUTPUT_DIR / "conditional_prediction_metrics.csv"
)

RESIDUAL_TESTS_FILE = (
    CONDITIONAL_OUTPUT_DIR / "conditional_residual_cluster_tests.csv"
)

RESIDUAL_PROFILES_FILE = (
    CONDITIONAL_OUTPUT_DIR / "conditional_residual_cluster_profiles.csv"
)

PREDICTIONS_FILE = (
    CONDITIONAL_OUTPUT_DIR / "conditional_oof_predictions.csv"
)


# ---------------------------------------------------------
# Feature exclusions for variant C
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

EXCLUDED_FEATURES_C = DIRECTION_FEATURES | OTHER_IAT_FEATURES


# ---------------------------------------------------------
# Models and cross-validation
# ---------------------------------------------------------

N_SPLITS = 5

MODEL_CONFIGS = {
    "dummy_median": "dummy",
    "extra_trees": "extra_trees",
}


def make_model(model_name: str):
    if model_name == "dummy_median":
        return DummyRegressor(strategy="median")

    if model_name == "extra_trees":
        return ExtraTreesRegressor(
            n_estimators=500,
            min_samples_leaf=2,
            max_features=1.0,
            random_state=RANDOM_STATE,
            n_jobs=-1,
        )

    raise ValueError(f"Unknown model: {model_name}")


# ---------------------------------------------------------
# Statistical helpers
# ---------------------------------------------------------

def benjamini_hochberg(p_values: np.ndarray) -> np.ndarray:
    p_values = np.asarray(p_values, dtype=float)
    q_values = np.full(len(p_values), np.nan)

    valid_indices = np.flatnonzero(np.isfinite(p_values))

    if len(valid_indices) == 0:
        return q_values

    valid_p = p_values[valid_indices]
    order = np.argsort(valid_p)
    sorted_p = valid_p[order]

    m = len(sorted_p)

    adjusted = sorted_p * m / np.arange(1, m + 1)
    adjusted = np.minimum.accumulate(adjusted[::-1])[::-1]
    adjusted = np.clip(adjusted, 0.0, 1.0)

    sorted_q = np.empty(m)
    sorted_q[order] = adjusted

    q_values[valid_indices] = sorted_q

    return q_values


def calculate_kw_effect_size(
    statistic: float,
    n_groups: int,
    n_samples: int,
) -> float:
    denominator = n_samples - n_groups

    if denominator <= 0:
        return np.nan

    return float(
        max(0.0, (statistic - n_groups + 1) / denominator)
    )


def evaluate_predictions(
    y_true_log: np.ndarray,
    y_pred_log: np.ndarray,
) -> dict:
    """
    Metrics are calculated primarily in log1p space.
    Raw-scale MAE is also reported for interpretation.
    """

    y_true_raw = np.expm1(y_true_log)
    y_pred_raw = np.expm1(np.maximum(y_pred_log, 0.0))

    return {
        "r2_log1p": float(r2_score(y_true_log, y_pred_log)),
        "mae_log1p": float(
            mean_absolute_error(y_true_log, y_pred_log)
        ),
        "rmse_log1p": float(
            np.sqrt(mean_squared_error(y_true_log, y_pred_log))
        ),
        "median_absolute_error_log1p": float(
            median_absolute_error(y_true_log, y_pred_log)
        ),
        "mae_raw": float(
            mean_absolute_error(y_true_raw, y_pred_raw)
        ),
        "median_flow_iat_min_raw": float(np.median(y_true_raw)),
    }


# ---------------------------------------------------------
# Main experiment
# ---------------------------------------------------------

def run():

    output_files = (
        METRICS_FILE,
        RESIDUAL_TESTS_FILE,
        RESIDUAL_PROFILES_FILE,
        PREDICTIONS_FILE,
    )

    if any(path.exists() for path in output_files):
        raise FileExistsError(
            "Conditional-information output already exists. "
            "Refusing to overwrite."
        )

    input_files = (ASSIGNMENTS_FILE, PROFILES_FILE)

    missing = [
        path for path in input_files
        if not path.is_file()
    ]

    if missing:
        raise FileNotFoundError(
            "Required input files not found: "
            + ", ".join(str(path) for path in missing)
        )

    assignments = pd.read_csv(ASSIGNMENTS_FILE)
    profiles = pd.read_csv(PROFILES_FILE)

    metric_results = []
    residual_test_results = []
    residual_profile_results = []
    prediction_results = []

    for seed in SAMPLE_SEEDS:

        print(f"\n{'=' * 70}")
        print(f"SEED {seed}")
        print(f"{'=' * 70}")

        source_features, _, scaler = load_source_scaler(seed)

        feature_positions = {
            name: i for i, name in enumerate(source_features)
        }

        for policy in OVERLAP_POLICIES:

            print(f"\nPolicy: {policy}")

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

            if len(common_ids) < N_SPLITS:
                print(
                    f"Skipping: only {len(common_ids)} common FPs"
                )
                continue

            baseline_features = get_usable_features(
                profiles, seed, BASELINE, policy
            )

            ablation_features = get_usable_features(
                profiles, seed, ABLATION, policy
            )

            ablation_set = set(ablation_features)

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

            if len(control_features) < 1:
                raise ValueError(
                    f"No usable C features: seed={seed}, policy={policy}"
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

            rows = baseline.set_index("target_row_id").loc[common_ids]

            X_raw = rows[source_features].to_numpy(dtype=float)

            if not np.isfinite(X_raw).all():
                raise ValueError(
                    f"Non-finite input data: seed={seed}, policy={policy}"
                )

            # Reuse the source-train-fitted scaler from the
            # previous direction-control experiment.
            X_scaled = scaler.transform(X_raw)

            if not np.isfinite(X_scaled).all():
                raise ValueError(
                    f"Non-finite scaled data: seed={seed}, policy={policy}"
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

            # Target transformation reduces the influence
            # of extreme right-tail values.
            y_log = np.log1p(flow_iat_min_raw)

            n_samples = len(y_log)

            print(
                f"C features: {len(control_features)}; "
                f"common FPs: {n_samples}"
            )

            cv = KFold(
                n_splits=N_SPLITS,
                shuffle=True,
                random_state=RANDOM_STATE,
            )

            # -------------------------------------------------
            # Out-of-fold predictions
            # -------------------------------------------------

            predictions_by_model = {}

            for model_name in MODEL_CONFIGS:

                model = make_model(model_name)

                predictions = cross_val_predict(
                    model,
                    X_control,
                    y_log,
                    cv=cv,
                    method="predict",
                    n_jobs=None,
                )

                if not np.isfinite(predictions).all():
                    raise ValueError(
                        f"Non-finite predictions: {model_name}"
                    )

                predictions_by_model[model_name] = predictions

                metrics = evaluate_predictions(
                    y_log,
                    predictions,
                )

                metric_results.append({
                    "sample_seed": seed,
                    "overlap_policy": policy,
                    "model": model_name,
                    "n_common_fp": n_samples,
                    "n_control_features": len(control_features),
                    "n_cv_splits": N_SPLITS,
                    **metrics,
                })

                print(
                    f"{model_name}: "
                    f"OOF R2(log1p)={metrics['r2_log1p']:.4f}; "
                    f"MAE(log1p)={metrics['mae_log1p']:.4f}"
                )

                residuals = y_log - predictions

                for row_id, actual, predicted, residual in zip(
                    rows.index,
                    flow_iat_min_raw,
                    predictions,
                    residuals,
                ):
                    prediction_results.append({
                        "target_row_id": row_id,
                        "sample_seed": seed,
                        "overlap_policy": policy,
                        "model": model_name,
                        "flow_iat_min_raw": float(actual),
                        "flow_iat_min_log1p": float(
                            np.log1p(actual)
                        ),
                        "predicted_log1p": float(predicted),
                        "residual_log1p": float(residual),
                        "absolute_residual_log1p": float(
                            abs(residual)
                        ),
                    })

            # -------------------------------------------------
            # Cluster residual analysis
            # -------------------------------------------------

            for k in CLUSTER_CANDIDATES:

                if n_samples < k:
                    continue

                cluster_model = KMeans(
                    n_clusters=k,
                    random_state=RANDOM_STATE,
                    n_init=20,
                )

                labels = cluster_model.fit_predict(X_control)

                unique_labels = np.unique(labels)

                if len(unique_labels) < 2:
                    continue

                for model_name, predictions in predictions_by_model.items():

                    residuals = y_log - predictions
                    absolute_residuals = np.abs(residuals)

                    signed_groups = []
                    absolute_groups = []

                    for cluster_id in unique_labels:

                        mask = labels == cluster_id

                        signed_values = residuals[mask]
                        absolute_values = absolute_residuals[mask]

                        signed_groups.append(signed_values)
                        absolute_groups.append(absolute_values)

                        residual_profile_results.append({
                            "sample_seed": seed,
                            "overlap_policy": policy,
                            "model": model_name,
                            "k": k,
                            "cluster": int(cluster_id),
                            "n_samples": int(mask.sum()),
                            "residual_mean_log1p": float(
                                np.mean(signed_values)
                            ),
                            "residual_median_log1p": float(
                                np.median(signed_values)
                            ),
                            "residual_std_log1p": float(
                                np.std(signed_values)
                            ),
                            "absolute_residual_median_log1p": float(
                                np.median(absolute_values)
                            ),
                            "absolute_residual_q75_log1p": float(
                                np.quantile(absolute_values, 0.75)
                            ),
                        })

                    for residual_type, groups in (
                        ("signed_residual", signed_groups),
                        ("absolute_residual", absolute_groups),
                    ):

                        try:
                            kw = kruskal(*groups)

                            statistic = float(kw.statistic)
                            p_value = float(kw.pvalue)

                            effect = calculate_kw_effect_size(
                                statistic,
                                len(groups),
                                n_samples,
                            )

                        except ValueError:
                            statistic = np.nan
                            p_value = np.nan
                            effect = np.nan

                        residual_test_results.append({
                            "sample_seed": seed,
                            "overlap_policy": policy,
                            "model": model_name,
                            "k": k,
                            "residual_type": residual_type,
                            "n_common_fp": n_samples,
                            "n_control_features": len(control_features),
                            "n_clusters": len(unique_labels),
                            "kruskal_statistic": statistic,
                            "p_value": p_value,
                            "epsilon_squared": effect,
                        })

    # ---------------------------------------------------------
    # Validate and save outputs
    # ---------------------------------------------------------

    if not metric_results or not residual_test_results:
        raise RuntimeError(
            "No complete conditional-information results produced"
        )

    metrics_df = pd.DataFrame(metric_results)
    tests_df = pd.DataFrame(residual_test_results)
    profiles_df = pd.DataFrame(residual_profile_results)
    predictions_df = pd.DataFrame(prediction_results)

    # Correct signed and absolute residual test families separately.
    tests_df["fdr_q_value"] = np.nan

    for residual_type, indices in tests_df.groupby(
        "residual_type"
    ).groups.items():

        adjusted = benjamini_hochberg(
            tests_df.loc[indices, "p_value"].to_numpy()
        )

        tests_df.loc[indices, "fdr_q_value"] = adjusted

    tests_df["significant_fdr_0_05"] = (
        tests_df["fdr_q_value"] < 0.05
    )

    CONDITIONAL_OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    outputs = (
        (METRICS_FILE, metrics_df),
        (RESIDUAL_TESTS_FILE, tests_df),
        (RESIDUAL_PROFILES_FILE, profiles_df),
        (PREDICTIONS_FILE, predictions_df),
    )

    for output_path, dataframe in outputs:
        dataframe.to_csv(
            output_path,
            index=False,
            mode="x",
        )

        print(f"Created: {output_path}")

    print("\nCONDITIONAL-INFORMATION EXPERIMENT COMPLETED")

    print("\nPrediction metrics:")
    print(
        metrics_df.groupby("model").agg(
            n_runs=("r2_log1p", "count"),
            mean_r2_log1p=("r2_log1p", "mean"),
            median_r2_log1p=("r2_log1p", "median"),
            mean_mae_log1p=("mae_log1p", "mean"),
            mean_mae_raw=("mae_raw", "mean"),
        ).to_string()
    )

    print("\nResidual cluster tests:")
    print(
        tests_df.groupby(
            ["model", "residual_type", "k"]
        ).agg(
            n_tests=("p_value", "count"),
            significant_fdr=("significant_fdr_0_05", "sum"),
            mean_epsilon_squared=("epsilon_squared", "mean"),
        ).to_string()
    )


if __name__ == "__main__":
    run()
