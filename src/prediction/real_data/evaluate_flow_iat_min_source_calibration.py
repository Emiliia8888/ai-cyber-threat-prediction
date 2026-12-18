
from pathlib import Path
import sys
import warnings

import numpy as np
import pandas as pd

from sklearn.impute import SimpleImputer
from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)

warnings.filterwarnings("ignore", category=FutureWarning)

# ---------------------------------------------------------
# Project imports
# ---------------------------------------------------------

SCRIPT_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(SCRIPT_DIR))

from evaluate_tcp_sampling_stability import (  # noqa: E402
    SAMPLE_SEEDS,
    FILES,
    load_tcp_sample,
)

from compare_infiltration_feature_engineering import (  # noqa: E402
    build_models,
)


# ---------------------------------------------------------
# Configuration
# ---------------------------------------------------------

OUTPUT_DIR = (
    Path("reports")
    / "behavior_relabeling_v2"
)

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

TARGET_FPRS = [0.05, 0.10]

VARIANTS = {
    "baseline_all_76": [],
    "without_flow_iat_min": ["Flow IAT Min"],
}

TEST_SIZE = 0.20
SPLIT_RANDOM_STATE = 42

# ---------------------------------------------------------
# Helpers
# ---------------------------------------------------------


def remove_exact_overlaps(
    X_source: pd.DataFrame,
    y_source: np.ndarray,
    X_target: pd.DataFrame,
):
    """
    Remove source rows whose complete raw feature vectors
    occur in the target dataset.

    Overlap detection is performed before feature ablation.
    """

    source_hashes = pd.util.hash_pandas_object(
        X_source,
        index=False,
    )

    target_hashes = pd.util.hash_pandas_object(
        X_target,
        index=False,
    )

    target_hash_set = set(target_hashes.tolist())

    overlap_mask = source_hashes.isin(target_hash_set)

    removed = int(overlap_mask.sum())

    keep_mask = ~overlap_mask

    X_source_clean = (
        X_source.loc[keep_mask]
        .reset_index(drop=True)
    )

    y_source_clean = np.asarray(y_source)[
        keep_mask.to_numpy()
    ]

    return X_source_clean, y_source_clean, removed


def choose_threshold_for_fpr(
    y_true: np.ndarray,
    probabilities: np.ndarray,
    target_fpr: float,
):
    """
    Select the threshold with the highest validation TPR
    while keeping empirical validation FPR <= target_fpr.

    If multiple thresholds have the same TPR, prefer the
    one with lower FPR. If still tied, prefer the higher
    threshold.
    """

    fpr, tpr, thresholds = roc_curve(
        y_true,
        probabilities,
    )

    valid_indices = np.where(
        fpr <= target_fpr
    )[0]

    if len(valid_indices) == 0:
        raise RuntimeError(
            f"No threshold satisfies FPR <= {target_fpr}"
        )

    best_tpr = np.max(tpr[valid_indices])

    candidates = valid_indices[
        np.isclose(tpr[valid_indices], best_tpr)
    ]

    # Prefer the lowest FPR among candidates.
    candidate_fprs = fpr[candidates]
    candidates = candidates[
        np.isclose(
            candidate_fprs,
            np.min(candidate_fprs),
        )
    ]

    # Prefer the highest threshold if still tied.
    best_index = candidates[
        np.argmax(thresholds[candidates])
    ]

    return {
        "threshold": float(thresholds[best_index]),
        "validation_fpr": float(fpr[best_index]),
        "validation_tpr": float(tpr[best_index]),
    }


def calculate_metrics(
    y_true: np.ndarray,
    probabilities: np.ndarray,
    threshold: float,
):
    predictions = (
        probabilities >= threshold
    ).astype(int)

    tn, fp, fn, tp = confusion_matrix(
        y_true,
        predictions,
        labels=[0, 1],
    ).ravel()

    fpr = (
        fp / (fp + tn)
        if (fp + tn) > 0
        else np.nan
    )

    return {
        "accuracy": accuracy_score(
            y_true,
            predictions,
        ),
        "precision": precision_score(
            y_true,
            predictions,
            zero_division=0,
        ),
        "recall": recall_score(
            y_true,
            predictions,
            zero_division=0,
        ),
        "f1": f1_score(
            y_true,
            predictions,
            zero_division=0,
        ),
        "fpr": fpr,
        "roc_auc": roc_auc_score(
            y_true,
            probabilities,
        ),
        "pr_auc": average_precision_score(
            y_true,
            probabilities,
        ),
        "tn": int(tn),
        "fp": int(fp),
        "fn": int(fn),
        "tp": int(tp),
    }


def get_scenario_path(name: str) -> Path:
    """
    Resolve a scenario path from the FILES mapping.
    """

    if name not in FILES:
        raise KeyError(
            f"'{name}' not found in FILES. "
            f"Available keys: {list(FILES.keys())}"
        )

    return Path(FILES[name]).expanduser()


# ---------------------------------------------------------
# Main experiment
# ---------------------------------------------------------


def main():

    print("\n" + "=" * 100)
    print("SOURCE-VALIDATION THRESHOLD CALIBRATION")
    print("=" * 100)

    scenarios = {
        "Infil1": get_scenario_path("Infil1"),
        "Infil2": get_scenario_path("Infil2"),
    }

    directions = [
        ("Infil1", "Infil2"),
        ("Infil2", "Infil1"),
    ]

    all_results = []

    for source_name, target_name in directions:

        print("\n" + "=" * 100)
        print(f"{source_name} -> {target_name}")
        print("=" * 100)

        source_path = scenarios[source_name]
        target_path = scenarios[target_name]

        for sample_seed in SAMPLE_SEEDS:

            print(
                f"\nSampling seed: {sample_seed}"
            )

            X_source, y_source = load_tcp_sample(
                source_path,
                sample_seed,
            )

            X_target, y_target = load_tcp_sample(
                target_path,
                sample_seed,
            )

            X_source = X_source.copy().reset_index(drop=True)
            X_target = X_target.copy().reset_index(drop=True)

            y_source = np.asarray(y_source)
            y_target = np.asarray(y_target)

            # Remove exact overlaps using all original features.
            X_source, y_source, removed = remove_exact_overlaps(
                X_source,
                y_source,
                X_target,
            )

            print(
                f"Removed exact source overlaps: {removed}"
            )

            # Split source data into train and validation.
            (
                X_train,
                X_validation,
                y_train,
                y_validation,
            ) = train_test_split(
                X_source,
                y_source,
                test_size=TEST_SIZE,
                random_state=SPLIT_RANDOM_STATE,
                stratify=y_source,
            )

            for variant_name, removed_features in VARIANTS.items():

                print(
                    f"\nVariant: {variant_name}"
                )

                # Feature ablation happens after overlap removal.
                X_train_variant = X_train.drop(
                    columns=removed_features,
                    errors="ignore",
                )

                X_validation_variant = X_validation.drop(
                    columns=removed_features,
                    errors="ignore",
                )

                X_target_variant = X_target.drop(
                    columns=removed_features,
                    errors="ignore",
                )

                # Keep identical feature order.
                feature_columns = list(
                    X_train_variant.columns
                )

                X_validation_variant = (
                    X_validation_variant[feature_columns]
                )

                X_target_variant = (
                    X_target_variant[feature_columns]
                )

                # Fit preprocessing only on source training data.
                imputer = SimpleImputer(
                    strategy="median"
                )

                X_train_processed = imputer.fit_transform(
                    X_train_variant
                )

                X_validation_processed = imputer.transform(
                    X_validation_variant
                )

                X_target_processed = imputer.transform(
                    X_target_variant
                )

                # Build a fresh XGBoost model.
                model = build_models()["XGBoost"]

                model.fit(
                    X_train_processed,
                    y_train,
                )

                # Validation probabilities are used only
                # to calibrate the threshold.
                validation_probabilities = (
                    model.predict_proba(
                        X_validation_processed
                    )[:, 1]
                )

                # Target probabilities are evaluated only
                # after thresholds have been selected.
                target_probabilities = (
                    model.predict_proba(
                        X_target_processed
                    )[:, 1]
                )

                # Threshold-independent metrics.
                target_roc_auc = roc_auc_score(
                    y_target,
                    target_probabilities,
                )

                target_pr_auc = average_precision_score(
                    y_target,
                    target_probabilities,
                )

                print(
                    f"Target ROC-AUC={target_roc_auc:.4f} | "
                    f"PR-AUC={target_pr_auc:.4f}"
                )

                # Calibrate and evaluate each target FPR.
                for target_fpr in TARGET_FPRS:

                    calibration = choose_threshold_for_fpr(
                        y_validation,
                        validation_probabilities,
                        target_fpr,
                    )

                    threshold = calibration["threshold"]

                    target_metrics = calculate_metrics(
                        y_target,
                        target_probabilities,
                        threshold,
                    )

                    result = {
                        "direction": (
                            f"{source_name}_to_{target_name}"
                        ),
                        "source": source_name,
                        "target": target_name,
                        "sampling_seed": sample_seed,
                        "variant": variant_name,
                        "target_fpr": target_fpr,
                        "threshold": threshold,
                        "validation_fpr": (
                            calibration["validation_fpr"]
                        ),
                        "validation_tpr": (
                            calibration["validation_tpr"]
                        ),
                        "target_roc_auc": target_roc_auc,
                        "target_pr_auc": target_pr_auc,
                        **target_metrics,
                    }

                    all_results.append(result)

                    print(
                        f"  Target FPR={target_fpr:.0%} | "
                        f"threshold={threshold:.5f} | "
                        f"validation FPR="
                        f"{calibration['validation_fpr']:.4f} | "
                        f"target FPR={target_metrics['fpr']:.4f} | "
                        f"target Recall={target_metrics['recall']:.4f} | "
                        f"target Precision={target_metrics['precision']:.4f} | "
                        f"target F1={target_metrics['f1']:.4f}"
                    )

    # -----------------------------------------------------
    # Save detailed results
    # -----------------------------------------------------

    details = pd.DataFrame(all_results)

    details_path = (
        OUTPUT_DIR
        / "flow_iat_min_source_calibration_details.csv"
    )

    details.to_csv(
        details_path,
        index=False,
    )

    # -----------------------------------------------------
    # Summary across sampling seeds
    # -----------------------------------------------------

    metric_columns = [
        "threshold",
        "validation_fpr",
        "validation_tpr",
        "accuracy",
        "precision",
        "recall",
        "f1",
        "fpr",
        "roc_auc",
        "pr_auc",
    ]

    summary = (
        details
        .groupby(
            [
                "direction",
                "variant",
                "target_fpr",
            ]
        )[metric_columns]
        .agg(["mean", "std"])
        .reset_index()
    )

    summary_path = (
        OUTPUT_DIR
        / "flow_iat_min_source_calibration_summary.csv"
    )

    summary.to_csv(
        summary_path,
        index=False,
    )

    # -----------------------------------------------------
    # Readable console summary
    # -----------------------------------------------------

    print("\n" + "=" * 100)
    print("SOURCE-CALIBRATED THRESHOLD RESULTS")
    print("=" * 100)

    for direction in details["direction"].unique():

        print(f"\n{direction}")

        direction_data = details[
            details["direction"] == direction
        ]

        for variant in VARIANTS:

            print(f"\n  {variant}")

            variant_data = direction_data[
                direction_data["variant"] == variant
            ]

            for target_fpr in TARGET_FPRS:

                subset = variant_data[
                    variant_data["target_fpr"] == target_fpr
                ]

                print(
                    f"\n    Requested validation FPR: "
                    f"{target_fpr:.0%}"
                )

                for metric in [
                    "threshold",
                    "validation_fpr",
                    "fpr",
                    "recall",
                    "precision",
                    "f1",
                    "roc_auc",
                    "pr_auc",
                ]:

                    mean_value = subset[metric].mean()
                    std_value = subset[metric].std()

                    print(
                        f"      {metric:20s}: "
                        f"{mean_value:.4f} ± {std_value:.4f}"
                    )

    print("\n" + "=" * 100)
    print("Saved:")
    print(details_path)
    print(summary_path)
    print("=" * 100)


if __name__ == "__main__":
    main()
