from __future__ import annotations

import warnings
from pathlib import Path

import numpy as np
import pandas as pd

from scipy.optimize import linear_sum_assignment
from scipy.spatial.distance import cdist
from scipy.stats import mannwhitneyu, wilcoxon

from sklearn.impute import SimpleImputer
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import RobustScaler
from xgboost import XGBClassifier

from evaluate_tcp_sampling_stability import (
    FILES,
    SAMPLE_SEEDS,
    load_tcp_sample,
)

from compare_infiltration_feature_engineering import build_models


warnings.filterwarnings("ignore", category=RuntimeWarning)

ROOT = Path(__file__).resolve().parents[3]

OUTPUT_DIR = (
    ROOT
    / "reports"
    / "behavior_relabeling_v2"
    / "fp_control_matching"
)

DIRECTIONS = [
    ("Infil2", "Infil1"),
]

VARIANTS = [
    "baseline_all_76",
    "without_flow_iat_min",
]

FP_THRESHOLD = 0.90
CONTROL_THRESHOLD = 0.50
CALIPER = 0.25

# Features used to match FP and Benign Control flows.
MATCH_FEATURES = [
    "Total Fwd Packets",
    "Total Backward Packets",
    "Flow Duration",
]

# Features compared after matching.
COMPARE_FEATURES = [
    "Fwd IAT Min",
    "Bwd IAT Total",
    "Bwd IAT Max",
    "Active Max",
    "Bwd Packets/s",
]


def standardized_mean_difference(
    x: np.ndarray,
    y: np.ndarray,
) -> float:
    """Standardized mean difference between two independent groups."""

    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)

    x = x[np.isfinite(x)]
    y = y[np.isfinite(y)]

    if len(x) < 2 or len(y) < 2:
        return np.nan

    pooled_sd = np.sqrt(
        (np.var(x, ddof=1) + np.var(y, ddof=1)) / 2
    )

    if pooled_sd == 0:
        return 0.0 if np.mean(x) == np.mean(y) else np.nan

    return float((np.mean(x) - np.mean(y)) / pooled_sd)


def safe_wilcoxon(
    fp_values: np.ndarray,
    control_values: np.ndarray,
) -> float:
    differences = np.asarray(fp_values) - np.asarray(control_values)

    if np.allclose(differences, 0):
        return 1.0

    try:
        return float(
            wilcoxon(
                fp_values,
                control_values,
                alternative="two-sided",
                zero_method="wilcox",
                method="approx",
            ).pvalue
        )
    except ValueError:
        return np.nan


def prepare_matching_matrix(
    frame: pd.DataFrame,
) -> tuple[np.ndarray, RobustScaler]:
    """
    Apply log1p and robust scaling to matching features.

    The scaler is fitted on the combined FP and Control candidate pool.
    """

    values = frame[MATCH_FEATURES].to_numpy(dtype=float)

    if not np.isfinite(values).all():
        raise ValueError("Non-finite values found in matching features.")

    if (values < 0).any():
        raise ValueError(
            "Negative values found in packet counts or Flow Duration."
        )

    transformed = np.log1p(values)

    scaler = RobustScaler()
    scaled = scaler.fit_transform(transformed)

    return scaled, scaler


def match_groups(
    target_frame: pd.DataFrame,
    fp_positions: np.ndarray,
    control_positions: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Maximum-cardinality 1:1 matching under a distance caliper.
    First maximizes valid pairs, then minimizes total distance.
    Unmatched FP observations are permitted.
    """

    if len(fp_positions) == 0 or len(control_positions) == 0:
        return (
            np.array([], dtype=int),
            np.array([], dtype=int),
            np.array([], dtype=float),
        )

    fp_frame = target_frame.iloc[fp_positions][MATCH_FEATURES]
    control_frame = target_frame.iloc[control_positions][MATCH_FEATURES]

    combined = pd.concat(
        [fp_frame, control_frame],
        axis=0,
        ignore_index=True,
    )

    scaled, _ = prepare_matching_matrix(combined)

    n_fp = len(fp_positions)
    n_control = len(control_positions)

    fp_scaled = scaled[:n_fp]
    control_scaled = scaled[n_fp:]

    distance_matrix = cdist(
        fp_scaled,
        control_scaled,
        metric="euclidean",
    )

    if not np.isfinite(distance_matrix).all():
        raise ValueError("Non-finite matching distances found.")

    allowed = distance_matrix <= CALIPER

    # Dummy columns allow FP observations to remain unmatched.
    # The penalty prioritizes the maximum number of valid pairs.
    unmatched_penalty = n_fp * CALIPER + 1.0
    forbidden_cost = unmatched_penalty * (n_fp + n_control + 2)

    cost_matrix = np.full(
        (n_fp, n_control + n_fp),
        forbidden_cost,
        dtype=float,
    )

    cost_matrix[:, :n_control] = np.where(
        allowed,
        distance_matrix,
        forbidden_cost,
    )

    cost_matrix[:, n_control:] = unmatched_penalty

    fp_indices, assigned_columns = linear_sum_assignment(cost_matrix)

    valid_assignments = assigned_columns < n_control

    fp_indices = fp_indices[valid_assignments]
    control_indices = assigned_columns[valid_assignments]

    matched_fp = fp_positions[fp_indices]
    matched_control = control_positions[control_indices]
    distances = distance_matrix[fp_indices, control_indices]

    return matched_fp, matched_control, distances


def run_experiment():

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    models = build_models()
    base_model = models["XGBoost"]

    pair_rows = []
    balance_rows = []
    comparison_rows = []
    metrics_rows = []

    print("\n" + "=" * 100)
    print("INFILTRATION CONFIDENT FP VS MATCHED BENIGN CONTROL")
    print("=" * 100)

    print("Seeds:", SAMPLE_SEEDS)
    print("Matching features:", MATCH_FEATURES)
    print("Comparison features:", COMPARE_FEATURES)
    print("FP threshold:", FP_THRESHOLD)
    print("Control threshold:", CONTROL_THRESHOLD)

    for source_name, target_name in DIRECTIONS:

        print("\n" + "=" * 100)
        print(f"DIRECTION: {source_name} -> {target_name}")
        print("=" * 100)

        source_path = FILES[source_name]
        target_path = FILES[target_name]

        for seed in SAMPLE_SEEDS:

            print(f"\nSampling seed: {seed}")

            X_source, y_source = load_tcp_sample(
                source_path,
                sample_seed=seed,
            )

            X_target, y_target = load_tcp_sample(
                target_path,
                sample_seed=seed,
            )

            X_source = X_source.copy()
            X_target = X_target.copy()

            y_source = np.asarray(y_source)
            y_target = np.asarray(y_target)

            # -------------------------------------------------
            # Remove exact raw feature-vector overlaps.
            # -------------------------------------------------

            source_hashes = pd.util.hash_pandas_object(
                X_source,
                index=False,
            )

            target_hashes = pd.util.hash_pandas_object(
                X_target,
                index=False,
            )

            overlap_hashes = set(source_hashes).intersection(
                set(target_hashes)
            )

            source_keep = ~source_hashes.isin(overlap_hashes)
            target_keep = ~target_hashes.isin(overlap_hashes)

            X_source = X_source.loc[
                source_keep
            ].reset_index(drop=True)

            y_source = y_source[source_keep.to_numpy()]

            X_target = X_target.loc[
                target_keep
            ].reset_index(drop=True)

            y_target = y_target[target_keep.to_numpy()]

            print(
                f"After overlap removal: "
                f"source={len(X_source)}, "
                f"target={len(X_target)}"
            )

            # -------------------------------------------------
            # Source-only train/validation split.
            # -------------------------------------------------

            X_train, X_val, y_train, y_val = train_test_split(
                X_source,
                y_source,
                test_size=0.20,
                random_state=42,
                stratify=y_source,
            )

            # Source-only medians for descriptive missing values.
            source_feature_frame = X_train[
                COMPARE_FEATURES + MATCH_FEATURES
            ].copy()

            source_feature_frame = source_feature_frame.replace(
                [np.inf, -np.inf],
                np.nan,
            )

            source_feature_medians = (
                source_feature_frame.median(numeric_only=True)
            )

            target_feature_frame = X_target[
                list(dict.fromkeys(
                    COMPARE_FEATURES + MATCH_FEATURES
                ))
            ].copy()

            target_feature_frame = target_feature_frame.replace(
                [np.inf, -np.inf],
                np.nan,
            )

            target_feature_frame = target_feature_frame.fillna(
                source_feature_medians
            )

            if target_feature_frame.isna().any().any():
                raise ValueError(
                    "Missing values remain after source-median imputation."
                )

            for variant in VARIANTS:

                print(f"\n  Variant: {variant}")

                feature_columns = list(X_train.columns)

                if variant == "without_flow_iat_min":
                    feature_columns = [
                        c for c in feature_columns
                        if c != "Flow IAT Min"
                    ]

                # -------------------------------------------------
                # Train model on source only.
                # -------------------------------------------------

                X_train_variant = X_train[feature_columns]
                X_target_variant = X_target[feature_columns]

                imputer = SimpleImputer(strategy="median")

                X_train_imp = imputer.fit_transform(
                    X_train_variant
                )

                X_target_imp = imputer.transform(
                    X_target_variant
                )

                model = XGBClassifier(**base_model.get_params())
                model.fit(X_train_imp, y_train)

                target_scores = model.predict_proba(
                    X_target_imp
                )[:, 1]

                # y=0 means Benign; y=1 means Infiltration.
                benign_mask = y_target == 0

                fp_mask = (
                    benign_mask
                    & (target_scores >= FP_THRESHOLD)
                )

                control_mask = (
                    benign_mask
                    & (target_scores < CONTROL_THRESHOLD)
                )

                fp_positions = np.flatnonzero(fp_mask)
                control_positions = np.flatnonzero(control_mask)

                print(
                    f"    FP={len(fp_positions)}, "
                    f"Control={len(control_positions)}"
                )

                if len(fp_positions) < 2 or len(control_positions) == 0:
                    print(
                        "    WARNING: insufficient FP or controls for matching."
                    )
                    continue

                # Matching: log1p + RobustScaler + optimal assignment.
                # -------------------------------------------------

                matched_fp, matched_control, distances = match_groups(
                    target_feature_frame,
                    fp_positions,
                    control_positions,
                )

                n_matched = len(matched_fp)

                if n_matched < 2:
                    print(
                        "    WARNING: fewer than two valid pairs "
                        f"within caliper={CALIPER:.2f}; skipping comparisons."
                    )
                    continue

                print(
                    f"    Matched pairs: {n_matched}; "
                    f"distance median={np.median(distances):.4f}; "
                    f"p95={np.percentile(distances, 95):.4f}"
                )

                # -------------------------------------------------
                # Matching quality: balance before and after.
                # -------------------------------------------------

                for feature in MATCH_FEATURES:

                    fp_all = target_feature_frame.iloc[
                        fp_positions
                    ][feature].to_numpy(dtype=float)

                    control_all = target_feature_frame.iloc[
                        control_positions
                    ][feature].to_numpy(dtype=float)

                    fp_matched = target_feature_frame.iloc[
                        matched_fp
                    ][feature].to_numpy(dtype=float)

                    control_matched = target_feature_frame.iloc[
                        matched_control
                    ][feature].to_numpy(dtype=float)

                    balance_rows.append({
                        "direction": f"{source_name}->{target_name}",
                        "sample_seed": seed,
                        "variant": variant,
                        "feature": feature,
                        "smd_before_matching": standardized_mean_difference(
                            fp_all,
                            control_all,
                        ),
                        "smd_after_matching": standardized_mean_difference(
                            fp_matched,
                            control_matched,
                        ),
                        "abs_smd_before": abs(
                            standardized_mean_difference(
                                fp_all,
                                control_all,
                            )
                        ),
                        "abs_smd_after": abs(
                            standardized_mean_difference(
                                fp_matched,
                                control_matched,
                            )
                        ),
                        "fp_median_before": float(np.median(fp_all)),
                        "control_median_before": float(
                            np.median(control_all)
                        ),
                        "fp_median_after": float(np.median(fp_matched)),
                        "control_median_after": float(
                            np.median(control_matched)
                        ),
                    })

                # -------------------------------------------------
                # Paired feature comparisons after matching.
                # -------------------------------------------------

                comparison_features = list(COMPARE_FEATURES)

                if variant == "without_flow_iat_min":
                    comparison_features = [
                        f for f in comparison_features
                        if f != "Flow IAT Min"
                    ]

                for feature in comparison_features:

                    fp_values = target_feature_frame.iloc[
                        matched_fp
                    ][feature].to_numpy(dtype=float)

                    control_values = target_feature_frame.iloc[
                        matched_control
                    ][feature].to_numpy(dtype=float)

                    differences = fp_values - control_values

                    test_p = safe_wilcoxon(
                        fp_values,
                        control_values,
                    )

                    comparison_rows.append({
                        "direction": f"{source_name}->{target_name}",
                        "sample_seed": seed,
                        "variant": variant,
                        "feature": feature,
                        "n_pairs": n_matched,
                        "fp_median": float(np.median(fp_values)),
                        "matched_control_median": float(
                            np.median(control_values)
                        ),
                        "median_paired_difference": float(
                            np.median(differences)
                        ),
                        "mean_paired_difference": float(
                            np.mean(differences)
                        ),
                        "positive_difference_fraction": float(
                            np.mean(differences > 0)
                        ),
                        "negative_difference_fraction": float(
                            np.mean(differences < 0)
                        ),
                        "zero_difference_fraction": float(
                            np.mean(differences == 0)
                        ),
                        "wilcoxon_p_value": test_p,
                        "cliffs_delta_unmatched": np.nan,
                    })

                # -------------------------------------------------
                # Pair-level output.
                # -------------------------------------------------

                pair_data = {
                    "direction": f"{source_name}->{target_name}",
                    "sample_seed": seed,
                    "variant": variant,
                    "pair_number": np.arange(n_matched),
                    "fp_target_position": matched_fp,
                    "control_target_position": matched_control,
                    "matching_distance": distances,
                }

                for feature in MATCH_FEATURES:
                    pair_data[f"fp_{feature}"] = (
                        target_feature_frame.iloc[matched_fp][
                            feature
                        ].to_numpy()
                    )
                    pair_data[f"control_{feature}"] = (
                        target_feature_frame.iloc[matched_control][
                            feature
                        ].to_numpy()
                    )

                for feature in comparison_features:
                    pair_data[f"fp_{feature}"] = (
                        target_feature_frame.iloc[matched_fp][
                            feature
                        ].to_numpy()
                    )
                    pair_data[f"control_{feature}"] = (
                        target_feature_frame.iloc[matched_control][
                            feature
                        ].to_numpy()
                    )

                pair_rows.append(pd.DataFrame(pair_data))

                # -------------------------------------------------
                # Metrics.
                # -------------------------------------------------

                metrics_rows.append({
                    "direction": f"{source_name}->{target_name}",
                    "sample_seed": seed,
                    "variant": variant,
                    "caliper": CALIPER,
                    "n_target_benign": int(benign_mask.sum()),
                    "n_confident_fp": len(fp_positions),
                    "n_control_available": len(control_positions),
                    "n_matched_pairs": n_matched,
                    "n_unmatched_fp": len(fp_positions) - n_matched,
                    "matching_fraction_of_fp": (
                        n_matched / len(fp_positions)
                    ),
                    "unmatched_fraction_of_fp": (
                        (len(fp_positions) - n_matched) / len(fp_positions)
                    ),
                    "distance_median": float(np.median(distances)),
                    "distance_p90": float(np.percentile(distances, 90)),
                    "distance_p95": float(np.percentile(distances, 95)),
                    "distance_max": float(np.max(distances)),
                    "confident_fp_rate_among_benign": float(
                        len(fp_positions) / benign_mask.sum()
                    ),
                })

    # ---------------------------------------------------------
    # Save outputs.
    # ---------------------------------------------------------

    pairs_df = (
        pd.concat(pair_rows, ignore_index=True)
        if pair_rows else pd.DataFrame()
    )

    balance_df = pd.DataFrame(balance_rows)
    comparison_df = pd.DataFrame(comparison_rows)
    metrics_df = pd.DataFrame(metrics_rows)

    outputs = {
        "matched_pairs.csv": pairs_df,
        "matching_balance.csv": balance_df,
        "matched_feature_comparison.csv": comparison_df,
        "matching_metrics.csv": metrics_df,
    }

    for filename, dataframe in outputs.items():
        path = OUTPUT_DIR / filename
        dataframe.to_csv(path, index=False)
        print(f"\nSaved: {path} ({len(dataframe)} rows)")

    # ---------------------------------------------------------
    # Aggregate summaries across sampling seeds.
    # ---------------------------------------------------------

    if not balance_df.empty:

        balance_summary = (
            balance_df.groupby(
                ["direction", "variant", "feature"],
                as_index=False,
            )
            .agg(
                seeds=("sample_seed", "nunique"),
                median_abs_smd_before=("abs_smd_before", "median"),
                median_abs_smd_after=("abs_smd_after", "median"),
                max_abs_smd_after=("abs_smd_after", "max"),
            )
        )

        path = OUTPUT_DIR / "matching_balance_summary.csv"
        balance_summary.to_csv(path, index=False)

        print("\nMATCHING BALANCE SUMMARY")
        print(
            balance_summary.round(4).to_string(index=False)
        )

    if not comparison_df.empty:

        comparison_summary = (
            comparison_df.groupby(
                ["direction", "variant", "feature"],
                as_index=False,
            )
            .agg(
                seeds=("sample_seed", "nunique"),
                median_fp=("fp_median", "median"),
                median_matched_control=(
                    "matched_control_median",
                    "median",
                ),
                median_paired_difference=(
                    "median_paired_difference",
                    "median",
                ),
                positive_difference_seeds=(
                    "median_paired_difference",
                    lambda x: int((x > 0).sum()),
                ),
                negative_difference_seeds=(
                    "median_paired_difference",
                    lambda x: int((x < 0).sum()),
                ),
                median_wilcoxon_p=(
                    "wilcoxon_p_value",
                    "median",
                ),
            )
        )

        path = OUTPUT_DIR / "matched_feature_summary.csv"
        comparison_summary.to_csv(path, index=False)

        print("\nMATCHED FEATURE SUMMARY")
        print(
            comparison_summary.round(5).to_string(index=False)
        )

    print("\n" + "=" * 100)
    print("MATCHING EXPERIMENT COMPLETED")
    print("=" * 100)
    print("Output directory:", OUTPUT_DIR)


if __name__ == "__main__":
    run_experiment()
