
import numpy as np
import pandas as pd

from pathlib import Path

from sklearn.impute import SimpleImputer
from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    average_precision_score,
    confusion_matrix,
)

from evaluate_tcp_sampling_stability import (
    load_tcp_sample,
    SAMPLE_SEEDS,
)

from compare_infiltration_feature_engineering import build_models


RANDOM_STATE = 42

TARGET_FEATURE = "Flow IAT Min"

VARIANTS = {
    "baseline_all_76": False,
    "without_flow_iat_min": True,
}

THRESHOLDS = [
    0.10,
    0.20,
    0.30,
    0.40,
    0.50,
    0.60,
    0.70,
    0.80,
    0.90,
]

OUTPUT_DIR = Path("reports/behavior_relabeling_v2")

DETAILS_FILE = (
    OUTPUT_DIR / "flow_iat_min_thresholds_details.csv"
)

SUMMARY_FILE = (
    OUTPUT_DIR / "flow_iat_min_thresholds_summary.csv"
)


def get_scenario_paths(source_name, target_name):
    data_dir = (
        Path.home()
        / "Desktop"
        / "CSE-CIC-IDS2018"
    )

    filenames = {
        "Infil1": (
            "Infil1-Wednesday-28-02-2018_"
            "TrafficForML_CICFlowMeter.parquet"
        ),
        "Infil2": (
            "Infil2-Thursday-01-03-2018_"
            "TrafficForML_CICFlowMeter.parquet"
        ),
    }

    return (
        data_dir / filenames[source_name],
        data_dir / filenames[target_name],
    )


def remove_exact_overlaps(X_source, X_target, y_target):
    source_hashes = set(
        pd.util.hash_pandas_object(
            X_source,
            index=False,
        ).values
    )

    target_hashes = pd.util.hash_pandas_object(
        X_target,
        index=False,
    ).values

    keep = np.array([
        value not in source_hashes
        for value in target_hashes
    ])

    return (
        X_target.loc[keep].reset_index(drop=True),
        np.asarray(y_target)[keep],
        int((~keep).sum()),
    )


def calculate_metrics(y_true, probabilities, threshold):
    predictions = (
        probabilities >= threshold
    ).astype(int)

    tn, fp, fn, tp = confusion_matrix(
        y_true,
        predictions,
        labels=[0, 1],
    ).ravel()

    return {
        "threshold": threshold,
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
        "fpr": (
            fp / (fp + tn)
            if (fp + tn) > 0
            else np.nan
        ),
        "tn": tn,
        "fp": fp,
        "fn": fn,
        "tp": tp,
    }


def main():
    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    directions = [
        ("Infil1", "Infil2"),
        ("Infil2", "Infil1"),
    ]

    all_rows = []

    for source_name, target_name in directions:

        print("\n" + "=" * 100)
        print(f"{source_name} -> {target_name}")
        print("=" * 100)

        source_path, target_path = get_scenario_paths(
            source_name,
            target_name,
        )

        if not source_path.exists():
            raise FileNotFoundError(source_path)

        if not target_path.exists():
            raise FileNotFoundError(target_path)

        for sampling_seed in SAMPLE_SEEDS:

            print(f"\nSampling seed: {sampling_seed}")

            X_source, y_source = load_tcp_sample(
                source_path,
                sampling_seed,
            )

            X_target, y_target = load_tcp_sample(
                target_path,
                sampling_seed,
            )

            X_source = X_source.reset_index(drop=True)
            X_target = X_target.reset_index(drop=True)

            y_source = np.asarray(y_source)
            y_target = np.asarray(y_target)

            if TARGET_FEATURE not in X_source.columns:
                raise ValueError(
                    f"{TARGET_FEATURE} not found in source."
                )

            if list(X_source.columns) != list(X_target.columns):
                raise ValueError(
                    "Source and target feature columns differ."
                )

            # Remove exact overlaps using original raw features.
            X_target, y_target, removed = remove_exact_overlaps(
                X_source,
                X_target,
                y_target,
            )

            print(f"Removed exact overlaps: {removed}")

            # Fixed source split for both variants.
            X_train, _, y_train, _ = train_test_split(
                X_source,
                y_source,
                test_size=0.20,
                random_state=RANDOM_STATE,
                stratify=y_source,
            )

            for variant, remove_feature in VARIANTS.items():

                if remove_feature:
                    X_train_variant = X_train.drop(
                        columns=[TARGET_FEATURE]
                    )

                    X_target_variant = X_target.drop(
                        columns=[TARGET_FEATURE]
                    )
                else:
                    X_train_variant = X_train.copy()
                    X_target_variant = X_target.copy()

                # Fit imputer on source training data only.
                imputer = SimpleImputer(
                    strategy="median"
                )

                X_train_ready = imputer.fit_transform(
                    X_train_variant
                )

                X_target_ready = imputer.transform(
                    X_target_variant
                )

                model = build_models()["XGBoost"]

                model.set_params(
                    random_state=RANDOM_STATE
                )

                model.fit(
                    X_train_ready,
                    y_train,
                )

                probabilities = model.predict_proba(
                    X_target_ready
                )[:, 1]

                roc_auc = roc_auc_score(
                    y_target,
                    probabilities,
                )

                pr_auc = average_precision_score(
                    y_target,
                    probabilities,
                )

                for threshold in THRESHOLDS:

                    metrics = calculate_metrics(
                        y_target,
                        probabilities,
                        threshold,
                    )

                    row = {
                        "direction": (
                            f"{source_name}_to_{target_name}"
                        ),
                        "sampling_seed": sampling_seed,
                        "variant": variant,
                        "n_features": X_train_variant.shape[1],
                        "target_rows": len(y_target),
                        "removed_overlaps": removed,
                        "roc_auc": roc_auc,
                        "pr_auc": pr_auc,
                        **metrics,
                    }

                    all_rows.append(row)

                print(
                    f"{variant:24s} | "
                    f"ROC-AUC={roc_auc:.4f} | "
                    f"PR-AUC={pr_auc:.4f}"
                )

    details = pd.DataFrame(all_rows)

    details.to_csv(
        DETAILS_FILE,
        index=False,
    )

    metric_columns = [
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
            ["direction", "variant", "threshold"]
        )[metric_columns]
        .agg(["mean", "std"])
        .reset_index()
    )

    summary.to_csv(
        SUMMARY_FILE,
        index=False,
    )

    print("\n" + "=" * 110)
    print("THRESHOLD ANALYSIS SUMMARY")
    print("=" * 110)

    for direction in details["direction"].unique():

        print(f"\n{direction}")

        direction_summary = summary[
            summary["direction"] == direction
        ]

        for variant in VARIANTS:

            print(f"\n{variant}")

            subset = direction_summary[
                direction_summary["variant"] == variant
            ]

            for _, row in subset.iterrows():

                threshold = row[("threshold", "")]

                print(
                    f"Threshold={threshold:.2f} | "
                    f"F1={row[('f1', 'mean')]:.4f} | "
                    f"Precision={row[('precision', 'mean')]:.4f} | "
                    f"Recall={row[('recall', 'mean')]:.4f} | "
                    f"FPR={row[('fpr', 'mean')]:.4f}"
                )

    print("\nSaved:")
    print(DETAILS_FILE)
    print(SUMMARY_FILE)


if __name__ == "__main__":
    main()
