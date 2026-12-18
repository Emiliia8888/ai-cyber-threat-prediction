
from __future__ import annotations

import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import mannwhitneyu

from sklearn.impute import SimpleImputer
from sklearn.model_selection import train_test_split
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
    / "fp_timing_profile"
)

DIRECTIONS = [("Infil2", "Infil1")]

VARIANTS = [
    "baseline_all_76",
    "without_flow_iat_min",
]

FP_THRESHOLD = 0.90
CONTROL_THRESHOLD = 0.50

TIMING_FEATURES = [
    "Flow Bytes/s",
    "Flow Packets/s",
    "Flow IAT Mean",
    "Flow IAT Std",
    "Flow IAT Max",
    "Flow IAT Min",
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
    "Fwd Packets/s",
    "Bwd Packets/s",
    "Active Mean",
    "Active Std",
    "Active Max",
    "Active Min",
    "Idle Mean",
    "Idle Std",
    "Idle Max",
    "Idle Min",
]


def cliffs_delta(x: np.ndarray, y: np.ndarray) -> float:
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)

    x = x[np.isfinite(x)]
    y = y[np.isfinite(y)]

    if len(x) == 0 or len(y) == 0:
        return np.nan

    combined = np.concatenate([x, y])
    ranks = pd.Series(combined).rank(method="average").to_numpy()

    rank_x = ranks[:len(x)].sum()
    u_x = rank_x - len(x) * (len(x) + 1) / 2

    return float(2 * u_x / (len(x) * len(y)) - 1)


def describe_group(values: np.ndarray, prefix: str) -> dict:
    values = np.asarray(values, dtype=float)
    values = values[np.isfinite(values)]

    if len(values) == 0:
        return {
            f"{prefix}_n": 0,
            f"{prefix}_zero_fraction": np.nan,
            f"{prefix}_p25": np.nan,
            f"{prefix}_median": np.nan,
            f"{prefix}_p75": np.nan,
            f"{prefix}_p90": np.nan,
            f"{prefix}_p95": np.nan,
            f"{prefix}_mean": np.nan,
            f"{prefix}_std": np.nan,
        }

    return {
        f"{prefix}_n": len(values),
        f"{prefix}_zero_fraction": float(np.mean(values == 0)),
        f"{prefix}_p25": float(np.percentile(values, 25)),
        f"{prefix}_median": float(np.median(values)),
        f"{prefix}_p75": float(np.percentile(values, 75)),
        f"{prefix}_p90": float(np.percentile(values, 90)),
        f"{prefix}_p95": float(np.percentile(values, 95)),
        f"{prefix}_mean": float(np.mean(values)),
        f"{prefix}_std": float(np.std(values)),
    }


def benjamini_hochberg(p_values):
    """Benjamini-Hochberg adjusted p-values."""
    p = np.asarray(p_values, dtype=float)
    result = np.full(len(p), np.nan)

    valid = np.isfinite(p)

    if not valid.any():
        return result

    pv = p[valid]
    n = len(pv)
    order = np.argsort(pv)
    ranked = pv[order]

    adjusted = ranked * n / np.arange(1, n + 1)
    adjusted = np.minimum.accumulate(adjusted[::-1])[::-1]
    adjusted = np.clip(adjusted, 0, 1)

    restored = np.empty(n)
    restored[order] = adjusted
    result[valid] = restored

    return result


def main():
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    base_model = build_models()["XGBoost"]

    details = []
    metrics = []

    print("\n" + "=" * 100)
    print("CONFIDENT FP VS BENIGN CONTROL: 26 TIMING / RATE FEATURES")
    print("=" * 100)

    print("Seeds:", SAMPLE_SEEDS)
    print("Features:", len(TIMING_FEATURES))
    print("FP threshold:", FP_THRESHOLD)
    print("Control threshold:", CONTROL_THRESHOLD)

    for source_name, target_name in DIRECTIONS:
        print(f"\nDIRECTION: {source_name} -> {target_name}")

        for seed in SAMPLE_SEEDS:
            print(f"\nSampling seed: {seed}")

            X_source, y_source = load_tcp_sample(
                FILES[source_name],
                sample_seed=seed,
            )
            X_target, y_target = load_tcp_sample(
                FILES[target_name],
                sample_seed=seed,
            )

            X_source = X_source.copy()
            X_target = X_target.copy()

            source_hashes = pd.util.hash_pandas_object(
                X_source,
                index=False,
            )
            target_hashes = pd.util.hash_pandas_object(
                X_target,
                index=False,
            )

            overlap = set(source_hashes).intersection(set(target_hashes))

            source_keep = ~source_hashes.isin(overlap)
            target_keep = ~target_hashes.isin(overlap)

            X_source = X_source.loc[source_keep].reset_index(drop=True)
            y_source = np.asarray(y_source)[source_keep.to_numpy()]

            X_target = X_target.loc[target_keep].reset_index(drop=True)
            y_target = np.asarray(y_target)[target_keep.to_numpy()]

            print(
                f"After overlap removal: "
                f"source={len(X_source)}, target={len(X_target)}"
            )

            missing = [
                feature for feature in TIMING_FEATURES
                if feature not in X_source.columns
                or feature not in X_target.columns
            ]

            if missing:
                raise ValueError(f"Missing timing features: {missing}")

            X_train, _, y_train, _ = train_test_split(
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

                imputer = SimpleImputer(strategy="median")

                X_train_imp = imputer.fit_transform(
                    X_train[feature_columns]
                )
                X_target_imp = imputer.transform(
                    X_target[feature_columns]
                )

                model = XGBClassifier(**base_model.get_params())
                model.fit(X_train_imp, y_train)

                scores = model.predict_proba(X_target_imp)[:, 1]

                benign_mask = np.asarray(y_target) == 0

                fp_mask = benign_mask & (scores >= FP_THRESHOLD)
                control_mask = benign_mask & (scores < CONTROL_THRESHOLD)

                fp_positions = np.flatnonzero(fp_mask)
                control_positions = np.flatnonzero(control_mask)

                print(
                    f"    FP={len(fp_positions)}, "
                    f"control={len(control_positions)}"
                )

                metrics.append({
                    "direction": f"{source_name}->{target_name}",
                    "sample_seed": seed,
                    "variant": variant,
                    "n_target_benign": int(benign_mask.sum()),
                    "n_confident_fp": int(fp_mask.sum()),
                    "n_control": int(control_mask.sum()),
                    "fp_rate": float(fp_mask.sum() / benign_mask.sum()),
                })

                # Descriptive feature values are kept in original units.
                # Missing/infinite values are replaced using source-training
                # medians only.
                source_features = X_train[TIMING_FEATURES].replace(
                    [np.inf, -np.inf],
                    np.nan,
                )
                target_features = X_target[TIMING_FEATURES].replace(
                    [np.inf, -np.inf],
                    np.nan,
                )

                source_medians = source_features.median()
                target_features = target_features.fillna(source_medians)

                active_features = [
                    f for f in TIMING_FEATURES
                    if not (
                        variant == "without_flow_iat_min"
                        and f == "Flow IAT Min"
                    )
                ]

                for feature in active_features:
                    fp_values = target_features.iloc[
                        fp_positions
                    ][feature].to_numpy(dtype=float)

                    control_values = target_features.iloc[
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

                    row = {
                        "direction": f"{source_name}->{target_name}",
                        "sample_seed": seed,
                        "variant": variant,
                        "feature": feature,
                        "mann_whitney_u": float(test.statistic),
                        "p_value": float(test.pvalue),
                        "cliffs_delta": cliffs_delta(
                            fp_values,
                            control_values,
                        ),
                        "median_difference": float(
                            np.median(fp_values)
                            - np.median(control_values)
                        ),
                    }

                    row.update(describe_group(fp_values, "fp"))
                    row.update(describe_group(control_values, "control"))

                    details.append(row)

    details_df = pd.DataFrame(details)
    metrics_df = pd.DataFrame(metrics)

    if not details_df.empty:
        # Correct across all tested features within each seed and variant.
        details_df["p_value_bh"] = np.nan

        for (_, _), indexes in details_df.groupby(
            ["sample_seed", "variant"]
        ).groups.items():
            details_df.loc[indexes, "p_value_bh"] = benjamini_hochberg(
                details_df.loc[indexes, "p_value"].to_numpy()
            )

        summary = (
            details_df.groupby(
                ["variant", "feature"],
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
                median_fp_zero_fraction=("fp_zero_fraction", "median"),
                median_control_zero_fraction=(
                    "control_zero_fraction",
                    "median",
                ),
                median_p_value=("p_value", "median"),
                median_bh_p_value=("p_value_bh", "median"),
                significant_bh_seeds=(
                    "p_value_bh",
                    lambda x: int((x < 0.05).sum()),
                ),
            )
        )

        details_df.to_csv(
            OUTPUT_DIR / "timing_feature_details.csv",
            index=False,
        )
        summary.to_csv(
            OUTPUT_DIR / "timing_feature_summary.csv",
            index=False,
        )

        print("\n" + "=" * 100)
        print("TIMING FEATURE SUMMARY")
        print("=" * 100)

        print(
            summary.sort_values(
                ["variant", "median_bh_p_value"]
            ).round(5).to_string(index=False)
        )

    metrics_df.to_csv(
        OUTPUT_DIR / "timing_fp_metrics.csv",
        index=False,
    )

    print("\nOutput directory:", OUTPUT_DIR)
    print("Experiment completed.")


if __name__ == "__main__":
    main()
