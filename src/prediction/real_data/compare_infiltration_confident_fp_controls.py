
from __future__ import annotations

import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import mannwhitneyu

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
    / "fp_control_comparison"
)

FEATURES = [
    "Fwd IAT Min",
    "Bwd IAT Total",
    "Bwd IAT Max",
    "Active Max",
    "Bwd Packets/s",
]

DIRECTIONS = [
    ("Infil2", "Infil1"),
]

VARIANTS = [
    "baseline_all_76",
    "without_flow_iat_min",
]

FP_THRESHOLD = 0.90
CONTROL_THRESHOLD = 0.50


def cliffs_delta(x: np.ndarray, y: np.ndarray) -> float:
    """Cliff's delta: positive means x tends to be greater than y."""
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)

    x = x[np.isfinite(x)]
    y = y[np.isfinite(y)]

    if len(x) == 0 or len(y) == 0:
        return np.nan

    combined = np.concatenate([x, y])
    ranks = pd.Series(combined).rank(method="average").to_numpy()

    rank_x = ranks[: len(x)].sum()

    u_x = rank_x - len(x) * (len(x) + 1) / 2
    return float(2 * u_x / (len(x) * len(y)) - 1)


def describe_group(
    values: np.ndarray,
    group_name: str,
) -> dict:
    values = np.asarray(values, dtype=float)
    values = values[np.isfinite(values)]

    if len(values) == 0:
        return {
            f"{group_name}_n": 0,
            f"{group_name}_zero_fraction": np.nan,
            f"{group_name}_p25": np.nan,
            f"{group_name}_median": np.nan,
            f"{group_name}_p75": np.nan,
            f"{group_name}_p90": np.nan,
            f"{group_name}_p95": np.nan,
        }

    return {
        f"{group_name}_n": len(values),
        f"{group_name}_zero_fraction": float(np.mean(values == 0)),
        f"{group_name}_p25": float(np.percentile(values, 25)),
        f"{group_name}_median": float(np.median(values)),
        f"{group_name}_p75": float(np.percentile(values, 75)),
        f"{group_name}_p90": float(np.percentile(values, 90)),
        f"{group_name}_p95": float(np.percentile(values, 95)),
    }


def get_feature_frame(
    X: pd.DataFrame,
    variant: str,
) -> pd.DataFrame:
    missing = [f for f in FEATURES if f not in X.columns]

    if missing:
        raise ValueError(f"Missing features: {missing}")

    selected = X[FEATURES].copy()

    if variant == "without_flow_iat_min":
        # Flow IAT Min is not part of the comparison.
        # It is intentionally excluded from the output for this variant.
        pass

    return selected


def run_experiment():
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    models = build_models()
    base_model = models["XGBoost"]

    details = []
    metrics = []

    print("\n" + "=" * 100)
    print("CONFIDENT FALSE POSITIVES VS BENIGN CONTROL COMPARISON")
    print("=" * 100)

    print("Seeds:", SAMPLE_SEEDS)
    print("Features:", FEATURES)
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

            # Remove exact raw feature-vector overlaps.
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

            X_source = X_source.loc[source_keep].reset_index(drop=True)
            y_source = np.asarray(y_source)[source_keep.to_numpy()]

            X_target = X_target.loc[target_keep].reset_index(drop=True)
            y_target = np.asarray(y_target)[target_keep.to_numpy()]

            print(
                f"After overlap removal: "
                f"source={len(X_source)}, target={len(X_target)}"
            )

            X_train, X_val, y_train, y_val = train_test_split(
                X_source,
                y_source,
                test_size=0.20,
                random_state=42,
                stratify=y_source,
            )

            for variant in VARIANTS:
                print(f"  Variant: {variant}")

                feature_columns = list(X_train.columns)

                if variant == "without_flow_iat_min":
                    feature_columns = [
                        c for c in feature_columns
                        if c != "Flow IAT Min"
                    ]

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
                benign_mask = np.asarray(y_target) == 0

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
                    f"    Confident FP={len(fp_positions)}, "
                    f"Benign control={len(control_positions)}"
                )

                if len(fp_positions) < 2 or len(control_positions) < 2:
                    print("    WARNING: insufficient group size.")
                    continue

                # Keep original, unscaled feature values.
                # Imputation is applied using source-training medians.
                target_feature_frame = X_target[FEATURES].copy()

                target_feature_frame = target_feature_frame.replace(
                    [np.inf, -np.inf],
                    np.nan,
                )

                # Use source-only medians for descriptive missing-value
                # handling, never target-derived medians.
                source_feature_frame = X_train[FEATURES].copy()
                source_feature_frame = source_feature_frame.replace(
                    [np.inf, -np.inf],
                    np.nan,
                )

                source_feature_medians = source_feature_frame.median(
                    numeric_only=True
                )

                target_feature_frame = target_feature_frame.fillna(
                    source_feature_medians
                )

                for feature in FEATURES:
                    if (
                        variant == "without_flow_iat_min"
                        and feature == "Flow IAT Min"
                    ):
                        continue

                    fp_values = target_feature_frame.iloc[
                        fp_positions
                    ][feature].to_numpy(dtype=float)

                    control_values = target_feature_frame.iloc[
                        control_positions
                    ][feature].to_numpy(dtype=float)

                    fp_values = fp_values[np.isfinite(fp_values)]
                    control_values = control_values[
                        np.isfinite(control_values)
                    ]

                    if len(fp_values) < 2 or len(control_values) < 2:
                        continue

                    test = mannwhitneyu(
                        fp_values,
                        control_values,
                        alternative="two-sided",
                    )

                    delta = cliffs_delta(
                        fp_values,
                        control_values,
                    )

                    row = {
                        "direction": f"{source_name}->{target_name}",
                        "sample_seed": seed,
                        "variant": variant,
                        "feature": feature,
                        "mann_whitney_u": float(test.statistic),
                        "p_value": float(test.pvalue),
                        "cliffs_delta": delta,
                        "fp_minus_control_median": float(
                            np.median(fp_values)
                            - np.median(control_values)
                        ),
                    }

                    row.update(
                        describe_group(fp_values, "fp")
                    )

                    row.update(
                        describe_group(control_values, "control")
                    )

                    details.append(row)

                metrics.append({
                    "direction": f"{source_name}->{target_name}",
                    "sample_seed": seed,
                    "variant": variant,
                    "n_target_benign": int(benign_mask.sum()),
                    "n_confident_fp": int(fp_mask.sum()),
                    "n_control": int(control_mask.sum()),
                    "confident_fp_rate_among_benign": float(
                        fp_mask.sum() / benign_mask.sum()
                    ),
                })

    details_df = pd.DataFrame(details)
    metrics_df = pd.DataFrame(metrics)

    details_path = OUTPUT_DIR / "fp_control_feature_details.csv"
    metrics_path = OUTPUT_DIR / "fp_control_metrics.csv"

    details_df.to_csv(details_path, index=False)
    metrics_df.to_csv(metrics_path, index=False)

    if not details_df.empty:
        summary = (
            details_df.groupby(
                ["direction", "variant", "feature"],
                as_index=False,
            )
            .agg(
                seeds=("sample_seed", "nunique"),
                median_fp=("fp_median", "median"),
                median_control=("control_median", "median"),
                median_cliffs_delta=("cliffs_delta", "median"),
                positive_delta_seeds=(
                    "cliffs_delta",
                    lambda x: int((x > 0).sum()),
                ),
                negative_delta_seeds=(
                    "cliffs_delta",
                    lambda x: int((x < 0).sum()),
                ),
                median_p_value=("p_value", "median"),
                median_fp_zero_fraction=(
                    "fp_zero_fraction",
                    "median",
                ),
                median_control_zero_fraction=(
                    "control_zero_fraction",
                    "median",
                ),
            )
        )

        summary_path = OUTPUT_DIR / "fp_control_feature_summary.csv"
        summary.to_csv(summary_path, index=False)

        print("\n" + "=" * 100)
        print("FEATURE SUMMARY")
        print("=" * 100)

        print(
            summary.sort_values(
                ["variant", "feature"]
            ).round(5).to_string(index=False)
        )

    print("\n" + "=" * 100)
    print("OUTPUT FILES")
    print("=" * 100)
    print(details_path)
    print(metrics_path)

    if not details_df.empty:
        print(summary_path)

    print("\nExperiment completed.")


if __name__ == "__main__":
    run_experiment()
