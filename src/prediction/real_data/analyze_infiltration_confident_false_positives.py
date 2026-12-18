from __future__ import annotations

import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import mannwhitneyu
from sklearn.impute import SimpleImputer
from sklearn.model_selection import train_test_split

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
MIN_GROUP_SIZE = 5

VARIANTS = {
    "baseline_all_76": None,
    "without_flow_iat_min": "Flow IAT Min",
}

DIRECTIONS = [
    ("Infil2", "Infil1"),
    ("Infil1", "Infil2"),
]

PROJECT_ROOT = Path(__file__).resolve().parents[3]

OUTPUT_DIR = (
    PROJECT_ROOT
    / "reports"
    / "behavior_relabeling_v2"
    / "confident_false_positives"
)

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


# ============================================================
# HELPERS
# ============================================================

def resolve_path(value) -> Path:
    """Resolve a dataset path from the FILES mapping."""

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
            f"Available keys: {list(FILES.keys())}"
        )

    return resolve_path(FILES[scenario])


def remove_exact_overlaps(
    source_X: pd.DataFrame,
    target_X: pd.DataFrame,
    target_y: np.ndarray,
):
    """
    Remove target rows whose raw feature vectors occur in source data.
    """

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
        target_X.loc[keep_mask].copy(),
        target_y[keep_mask],
        int((~keep_mask).sum()),
    )


def get_positive_class_index(model) -> int:
    classes = list(model.classes_)

    if 1 not in classes:
        raise ValueError(
            f"Expected positive class 1, got model classes: {classes}"
        )

    return classes.index(1)


def safe_median(values) -> float:
    values = np.asarray(values, dtype=float)
    values = values[np.isfinite(values)]

    if len(values) == 0:
        return np.nan

    return float(np.median(values))


def safe_iqr(values) -> float:
    values = np.asarray(values, dtype=float)
    values = values[np.isfinite(values)]

    if len(values) == 0:
        return np.nan

    return float(
        np.percentile(values, 75)
        - np.percentile(values, 25)
    )


def calculate_feature_comparison(
    fp_values: np.ndarray,
    control_values: np.ndarray,
):
    """
    Compare confident false positives with correctly classified Benign.

    Cliff's delta:
        positive -> feature tends to be higher in confident FPs
        negative -> feature tends to be lower in confident FPs
    """

    fp_values = np.asarray(fp_values, dtype=float)
    control_values = np.asarray(control_values, dtype=float)

    fp_values = fp_values[np.isfinite(fp_values)]
    control_values = control_values[np.isfinite(control_values)]

    if (
        len(fp_values) < MIN_GROUP_SIZE
        or len(control_values) < MIN_GROUP_SIZE
    ):
        return None

    fp_median = safe_median(fp_values)
    control_median = safe_median(control_values)

    fp_iqr = safe_iqr(fp_values)
    control_iqr = safe_iqr(control_values)

    pooled_iqr = np.nanmean([fp_iqr, control_iqr])

    if not np.isfinite(pooled_iqr) or pooled_iqr == 0:
        median_effect = np.nan
    else:
        median_effect = (
            fp_median - control_median
        ) / pooled_iqr

    try:
        test = mannwhitneyu(
            fp_values,
            control_values,
            alternative="two-sided",
        )

        # U is for the first group: confident false positives.
        cliffs_delta = (
            2.0 * test.statistic
            / (len(fp_values) * len(control_values))
        ) - 1.0

        p_value = float(test.pvalue)

    except ValueError:
        cliffs_delta = np.nan
        p_value = np.nan

    return {
        "fp_median": fp_median,
        "control_median": control_median,
        "median_difference": fp_median - control_median,
        "pooled_iqr": pooled_iqr,
        "median_effect_iqr": median_effect,
        "cliffs_delta": float(cliffs_delta),
        "mannwhitney_p": p_value,
        "n_fp": len(fp_values),
        "n_control": len(control_values),
    }


# ============================================================
# SINGLE EXPERIMENT
# ============================================================

def run_experiment(
    source_name: str,
    target_name: str,
    variant_name: str,
    removed_feature: str | None,
    sample_seed: int,
):
    print("\n" + "=" * 90)
    print(
        f"{source_name} -> {target_name} | "
        f"{variant_name} | sampling seed={sample_seed}"
    )
    print("=" * 90)

    source_path = get_scenario_path(source_name)
    target_path = get_scenario_path(target_name)

    source_X, source_y = load_tcp_sample(
        source_path,
        sample_seed=sample_seed,
    )

    target_X, target_y = load_tcp_sample(
        target_path,
        sample_seed=sample_seed,
    )

    source_X = source_X.copy()
    target_X = target_X.copy()

    # Ensure the feature sets and ordering are identical.
    common_columns = [
        column
        for column in source_X.columns
        if column in target_X.columns
        and column not in EXCLUDED_COLUMNS
    ]

    source_X = source_X[common_columns]
    target_X = target_X[common_columns]

    if removed_feature is not None:
        if removed_feature not in source_X.columns:
            raise KeyError(
                f"Feature {removed_feature!r} not found. "
                f"Available columns: {list(source_X.columns)}"
            )

        source_X = source_X.drop(columns=[removed_feature])
        target_X = target_X.drop(columns=[removed_feature])

    # Remove exact source-target overlaps before training/evaluation.
    target_X, target_y, overlap_count = remove_exact_overlaps(
        source_X,
        target_X,
        target_y,
    )

    print(f"Source rows: {len(source_X):,}")
    print(f"Target rows after overlap removal: {len(target_X):,}")
    print(f"Removed overlapping target rows: {overlap_count:,}")
    print(f"Number of features: {source_X.shape[1]}")

    # Source-only train split. No target fitting or calibration.
    X_train, _, y_train, _ = train_test_split(
        source_X,
        source_y,
        test_size=0.20,
        random_state=RANDOM_STATE,
        stratify=source_y,
    )

    imputer = SimpleImputer(strategy="median")

    X_train_imputed = imputer.fit_transform(X_train)
    X_target_imputed = imputer.transform(target_X)

    model = build_models()["XGBoost"]

    model.fit(
        X_train_imputed,
        y_train,
    )

    positive_index = get_positive_class_index(model)

    target_scores = model.predict_proba(
        X_target_imputed
    )[:, positive_index]

    target_predictions = (
        target_scores >= CLASSIFICATION_THRESHOLD
    ).astype(int)

    # Labels: 0 = Benign, 1 = Infiltration.
    benign_mask = target_y == 0

    confident_fp_mask = (
        benign_mask
        & (target_scores >= CONFIDENT_FP_THRESHOLD)
    )

    correctly_classified_benign_mask = (
        benign_mask
        & (target_scores < CLASSIFICATION_THRESHOLD)
    )

    fp_count = int(confident_fp_mask.sum())
    control_count = int(
        correctly_classified_benign_mask.sum()
    )
    benign_count = int(benign_mask.sum())

    print(f"Target Benign rows: {benign_count:,}")
    print(f"Confident False Positives (score >= 0.90): {fp_count:,}")
    print(f"Correctly classified Benign (score < 0.50): {control_count:,}")

    if benign_count:
        print(
            "Confident FP rate among Benign: "
            f"{fp_count / benign_count:.4%}"
        )

    # Store individual confident false-positive samples.
    fp_indices = target_X.index[confident_fp_mask]

    fp_samples = target_X.loc[fp_indices].copy()
    fp_samples.insert(0, "original_index", fp_indices)
    fp_samples.insert(1, "sample_seed", sample_seed)
    fp_samples.insert(2, "source", source_name)
    fp_samples.insert(3, "target", target_name)
    fp_samples.insert(4, "variant", variant_name)
    fp_samples.insert(
        5,
        "attack_score",
        target_scores[confident_fp_mask],
    )

    # Compare feature distributions.
    feature_rows = []

    if (
        fp_count >= MIN_GROUP_SIZE
        and control_count >= MIN_GROUP_SIZE
    ):
        fp_data = target_X.loc[confident_fp_mask]
        control_data = target_X.loc[
            correctly_classified_benign_mask
        ]

        for feature in target_X.columns:
            result = calculate_feature_comparison(
                fp_data[feature].to_numpy(),
                control_data[feature].to_numpy(),
            )

            if result is None:
                continue

            feature_rows.append({
                "source": source_name,
                "target": target_name,
                "variant": variant_name,
                "sample_seed": sample_seed,
                "feature": feature,
                **result,
            })

    else:
        warnings.warn(
            "Not enough samples in one of the comparison groups. "
            "Feature comparison skipped for this run."
        )

    metrics = {
        "source": source_name,
        "target": target_name,
        "variant": variant_name,
        "sample_seed": sample_seed,
        "n_target": len(target_X),
        "n_target_benign": benign_count,
        "n_confident_fp": fp_count,
        "n_correct_benign": control_count,
        "confident_fp_rate": (
            fp_count / benign_count
            if benign_count else np.nan
        ),
        "n_removed_overlaps": overlap_count,
        "n_features": source_X.shape[1],
    }

    return metrics, feature_rows, fp_samples


# ============================================================
# SUMMARY
# ============================================================

def build_feature_summary(details: pd.DataFrame) -> pd.DataFrame:
    if details.empty:
        return pd.DataFrame()

    rows = []

    group_columns = [
        "source",
        "target",
        "variant",
        "feature",
    ]

    for keys, group in details.groupby(group_columns):
        source, target, variant, feature = keys

        deltas = group["cliffs_delta"].dropna().to_numpy()
        effects = group["median_effect_iqr"].dropna().to_numpy()

        if len(deltas) == 0:
            continue

        positive_count = int((deltas > 0).sum())
        negative_count = int((deltas < 0).sum())

        rows.append({
            "source": source,
            "target": target,
            "variant": variant,
            "feature": feature,
            "n_seeds": len(group),
            "median_cliffs_delta": float(np.median(deltas)),
            "mean_cliffs_delta": float(np.mean(deltas)),
            "median_abs_cliffs_delta": float(
                np.median(np.abs(deltas))
            ),
            "positive_delta_seeds": positive_count,
            "negative_delta_seeds": negative_count,
            "same_direction_seeds": max(
                positive_count,
                negative_count,
            ),
            "direction_consistency": max(
                positive_count,
                negative_count,
            ) / len(deltas),
            "median_effect_iqr": (
                float(np.nanmedian(effects))
                if len(effects) else np.nan
            ),
            "median_fp_value": float(
                group["fp_median"].median()
            ),
            "median_control_value": float(
                group["control_median"].median()
            ),
            "median_difference": float(
                group["median_difference"].median()
            ),
            "median_mannwhitney_p": float(
                group["mannwhitney_p"].median()
            ),
        })

    summary = pd.DataFrame(rows)

    if not summary.empty:
        summary = summary.sort_values(
            [
                "source",
                "target",
                "variant",
                "median_abs_cliffs_delta",
            ],
            ascending=[True, True, True, False],
        )

        summary["rank"] = (
            summary.groupby(
                ["source", "target", "variant"]
            )["median_abs_cliffs_delta"]
            .rank(method="first", ascending=False)
            .astype(int)
        )

    return summary


# ============================================================
# MAIN
# ============================================================

def main():
    all_metrics = []
    all_feature_rows = []
    all_fp_samples = []

    total_runs = (
        len(DIRECTIONS)
        * len(VARIANTS)
        * len(SAMPLE_SEEDS)
    )

    run_number = 0

    print("\n" + "=" * 90)
    print("CONFIDENT FALSE POSITIVE ANALYSIS")
    print("=" * 90)
    print(f"Sampling seeds: {SAMPLE_SEEDS}")
    print(f"Variants: {list(VARIANTS.keys())}")
    print(f"Directions: {DIRECTIONS}")
    print(f"Total model runs: {total_runs}")
    print(f"Output directory: {OUTPUT_DIR}")

    for source_name, target_name in DIRECTIONS:
        for variant_name, removed_feature in VARIANTS.items():
            for sample_seed in SAMPLE_SEEDS:
                run_number += 1

                print(
                    f"\nRUN {run_number}/{total_runs}"
                )

                metrics, feature_rows, fp_samples = run_experiment(
                    source_name=source_name,
                    target_name=target_name,
                    variant_name=variant_name,
                    removed_feature=removed_feature,
                    sample_seed=sample_seed,
                )

                all_metrics.append(metrics)
                all_feature_rows.extend(feature_rows)

                if not fp_samples.empty:
                    all_fp_samples.append(fp_samples)

    metrics_df = pd.DataFrame(all_metrics)
    details_df = pd.DataFrame(all_feature_rows)

    metrics_path = OUTPUT_DIR / "confident_fp_metrics.csv"
    details_path = OUTPUT_DIR / "confident_fp_feature_details.csv"
    fp_samples_path = OUTPUT_DIR / "confident_fp_samples.csv"
    summary_path = OUTPUT_DIR / "confident_fp_feature_summary.csv"

    metrics_df.to_csv(metrics_path, index=False)
    details_df.to_csv(details_path, index=False)

    if all_fp_samples:
        pd.concat(
            all_fp_samples,
            ignore_index=True,
        ).to_csv(fp_samples_path, index=False)

    feature_summary = build_feature_summary(details_df)
    feature_summary.to_csv(summary_path, index=False)

    print("\n" + "=" * 90)
    print("EXPERIMENT COMPLETED")
    print("=" * 90)

    print(f"\nMetrics: {metrics_path}")
    print(f"Feature details: {details_path}")
    print(f"Feature summary: {summary_path}")

    if all_fp_samples:
        print(f"Confident FP samples: {fp_samples_path}")

    print("\nCONFIDENT FP METRICS:")
    print(
        metrics_df[
            [
                "source",
                "target",
                "variant",
                "sample_seed",
                "n_target_benign",
                "n_confident_fp",
                "confident_fp_rate",
                "n_correct_benign",
            ]
        ].to_string(index=False)
    )

    if not feature_summary.empty:
        print("\nTOP 15 DIFFERENTIATING FEATURES:")
        print(
            feature_summary.groupby(
                ["source", "target", "variant"],
                group_keys=False,
            )
            .head(15)[
                [
                    "source",
                    "target",
                    "variant",
                    "rank",
                    "feature",
                    "median_cliffs_delta",
                    "direction_consistency",
                    "median_effect_iqr",
                ]
            ]
            .to_string(index=False)
        )
    else:
        print(
            "\nNo feature comparisons were produced. "
            "Check the number of confident false positives."
        )


if __name__ == "__main__":
    main()
