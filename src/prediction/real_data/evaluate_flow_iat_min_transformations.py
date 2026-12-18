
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

VARIANTS = [
    "original",
    "log1p",
    "winsorized",
]

OUTPUT_DIR = Path("reports/behavior_relabeling_v2")

DETAILS_FILE = (
    OUTPUT_DIR / "flow_iat_min_transformations_details.csv"
)

SUMMARY_FILE = (
    OUTPUT_DIR / "flow_iat_min_transformations_summary.csv"
)

METRICS = [
    "accuracy",
    "precision",
    "recall",
    "f1",
    "fpr",
    "roc_auc",
    "pr_auc",
]


def remove_exact_overlaps(X_source, X_target, y_target):
    """Remove target rows with exact raw feature-vector matches in source."""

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

    X_target_clean = (
        X_target.loc[keep]
        .reset_index(drop=True)
    )

    y_target_clean = np.asarray(y_target)[keep]

    removed = int((~keep).sum())

    return X_target_clean, y_target_clean, removed


def transform_feature(
    X,
    variant,
    lower=None,
    upper=None,
):
    """Transform Flow IAT Min without modifying the original dataframe."""

    X = X.copy()

    values = pd.to_numeric(
        X[TARGET_FEATURE],
        errors="coerce",
    )

    if variant == "original":
        return X

    elif variant == "log1p":
        # Flow IAT Min is non-negative.
        X[TARGET_FEATURE] = np.log1p(
            values.clip(lower=0)
        )

    elif variant == "winsorized":
        if lower is None or upper is None:
            raise ValueError(
                "Winsorization bounds must be supplied."
            )

        X[TARGET_FEATURE] = values.clip(
            lower=lower,
            upper=upper,
        )

    else:
        raise ValueError(
            f"Unknown transformation: {variant}"
        )

    return X


def evaluate_model(model, X, y):
    """Calculate classification and ranking metrics."""

    probabilities = model.predict_proba(X)[:, 1]

    predictions = (
        probabilities >= 0.5
    ).astype(int)

    tn, fp, fn, tp = confusion_matrix(
        y,
        predictions,
        labels=[0, 1],
    ).ravel()

    return {
        "accuracy": accuracy_score(
            y,
            predictions,
        ),
        "precision": precision_score(
            y,
            predictions,
            zero_division=0,
        ),
        "recall": recall_score(
            y,
            predictions,
            zero_division=0,
        ),
        "f1": f1_score(
            y,
            predictions,
            zero_division=0,
        ),
        "fpr": (
            fp / (fp + tn)
            if (fp + tn) > 0
            else np.nan
        ),
        "roc_auc": roc_auc_score(
            y,
            probabilities,
        ),
        "pr_auc": average_precision_score(
            y,
            probabilities,
        ),
        "tn": tn,
        "fp": fp,
        "fn": fn,
        "tp": tp,
    }


def get_scenario_paths(source_name, target_name):
    """Return paths to the two CIC-IDS2018 Infiltration scenarios."""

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


def run_experiment():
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

        print("\n" + "=" * 90)
        print(f"{source_name} -> {target_name}")
        print("=" * 90)

        source_path, target_path = get_scenario_paths(
            source_name,
            target_name,
        )

        if not source_path.exists():
            raise FileNotFoundError(source_path)

        if not target_path.exists():
            raise FileNotFoundError(target_path)

        for sampling_seed in SAMPLE_SEEDS:

            print(
                f"\nSampling seed: {sampling_seed}"
            )

            X_source, y_source = load_tcp_sample(
                source_path,
                sampling_seed,
            )

            X_target, y_target = load_tcp_sample(
                target_path,
                sampling_seed,
            )

            # Correct handling of pandas and NumPy outputs.
            X_source = X_source.reset_index(
                drop=True
            )

            y_source = np.asarray(y_source)

            X_target = X_target.reset_index(
                drop=True
            )

            y_target = np.asarray(y_target)

            if TARGET_FEATURE not in X_source.columns:
                raise ValueError(
                    f"{TARGET_FEATURE} not found in source features."
                )

            if TARGET_FEATURE not in X_target.columns:
                raise ValueError(
                    f"{TARGET_FEATURE} not found in target features."
                )

            # Ensure identical feature columns and order.
            if list(X_source.columns) != list(X_target.columns):
                raise ValueError(
                    "Source and target feature columns do not match."
                )

            # Remove exact raw feature-vector overlaps.
            X_target, y_target, removed = (
                remove_exact_overlaps(
                    X_source,
                    X_target,
                    y_target,
                )
            )

            print(
                f"Removed exact source-target overlaps: {removed}"
            )

            if len(X_target) == 0:
                raise ValueError(
                    "No target rows remain after overlap removal."
                )

            # Split source data only.
            X_train, _, y_train, _ = train_test_split(
                X_source,
                y_source,
                test_size=0.20,
                random_state=RANDOM_STATE,
                stratify=y_source,
            )

            # Calculate winsorization limits on source training data only.
            source_values = pd.to_numeric(
                X_train[TARGET_FEATURE],
                errors="coerce",
            )

            lower = source_values.quantile(0.01)
            upper = source_values.quantile(0.99)

            for variant in VARIANTS:

                X_train_variant = transform_feature(
                    X_train,
                    variant,
                    lower,
                    upper,
                )

                X_target_variant = transform_feature(
                    X_target,
                    variant,
                    lower,
                    upper,
                )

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

                # Build a fresh model for every variant.
                model = build_models()["XGBoost"]

                model.set_params(
                    random_state=RANDOM_STATE
                )

                model.fit(
                    X_train_ready,
                    y_train,
                )

                metrics = evaluate_model(
                    model,
                    X_target_ready,
                    y_target,
                )

                row = {
                    "source": source_name,
                    "target": target_name,
                    "direction": (
                        f"{source_name}_to_{target_name}"
                    ),
                    "sampling_seed": sampling_seed,
                    "variant": variant,
                    "n_features": X_train.shape[1],
                    "target_rows": len(y_target),
                    "removed_overlaps": removed,
                    "winsor_lower": lower,
                    "winsor_upper": upper,
                    **metrics,
                }

                all_rows.append(row)

                print(
                    f"{variant:12s} | "
                    f"ROC-AUC={metrics['roc_auc']:.4f} | "
                    f"PR-AUC={metrics['pr_auc']:.4f} | "
                    f"F1={metrics['f1']:.4f} | "
                    f"FPR={metrics['fpr']:.4f}"
                )

    # Save detailed results.
    details = pd.DataFrame(all_rows)

    details.to_csv(
        DETAILS_FILE,
        index=False,
    )

    # Calculate mean and standard deviation across sampling seeds.
    summary = (
        details
        .groupby(
            ["direction", "variant"]
        )[METRICS]
        .agg(["mean", "std"])
        .reset_index()
    )

    summary.to_csv(
        SUMMARY_FILE,
        index=False,
    )

    print("\n" + "=" * 100)
    print("TRANSFORMATION EXPERIMENT SUMMARY")
    print("=" * 100)

    for direction in details["direction"].unique():

        print(f"\n{direction}")

        subset = summary[
            summary["direction"] == direction
        ]

        for _, row in subset.iterrows():

            variant = row[("variant", "")]

            print(
                f"{variant:12s} | "
                f"ROC-AUC="
                f"{row[('roc_auc', 'mean')]:.4f} "
                f"+/- {row[('roc_auc', 'std')]:.4f} | "
                f"PR-AUC="
                f"{row[('pr_auc', 'mean')]:.4f} "
                f"+/- {row[('pr_auc', 'std')]:.4f} | "
                f"F1="
                f"{row[('f1', 'mean')]:.4f} | "
                f"FPR="
                f"{row[('fpr', 'mean')]:.4f}"
            )

    print("\nSaved:")
    print(DETAILS_FILE)
    print(SUMMARY_FILE)


if __name__ == "__main__":
    run_experiment()
