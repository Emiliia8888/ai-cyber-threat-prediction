
from pathlib import Path
import warnings

import numpy as np
import pandas as pd

from sklearn.impute import SimpleImputer
from sklearn.model_selection import train_test_split

from evaluate_tcp_sampling_stability import (
    SAMPLE_SEEDS,
    FILES,
    load_tcp_sample,
)
from compare_infiltration_feature_engineering import build_models


warnings.filterwarnings("ignore", category=FutureWarning)

RANDOM_STATE = 42
TEST_SIZE = 0.20
DECISION_THRESHOLD = 0.50

UNCERTAINTY_LOW = 0.40
UNCERTAINTY_HIGH = 0.60

HIGH_CONFIDENCE = 0.90
LOW_CONFIDENCE = 0.10

OUTPUT_DIR = (
    Path("reports")
    / "behavior_relabeling_v2"
    / "score_error_regions"
)

VARIANTS = {
    "baseline_all_76": None,
    "without_flow_iat_min": "Flow IAT Min",
}


def get_scenario_path(name):
    """Resolve scenario path from the existing FILES mapping."""
    value = FILES[name]

    if isinstance(value, dict):
        value = value.get("path", value.get("file"))

    return Path(value).expanduser()


def remove_exact_overlaps(X_source, y_source, X_target):
    """
    Remove source rows whose complete raw feature vectors
    occur in the target sample.
    """
    source_hashes = pd.util.hash_pandas_object(
        X_source,
        index=False,
    )

    target_hashes = set(
        pd.util.hash_pandas_object(
            X_target,
            index=False,
        ).tolist()
    )

    keep_mask = ~source_hashes.isin(target_hashes)

    removed = int((~keep_mask).sum())

    return (
        X_source.loc[keep_mask].reset_index(drop=True),
        np.asarray(y_source)[keep_mask.to_numpy()],
        removed,
    )


def calculate_class_error_regions(y_true, scores, dataset_name,
                                  direction, variant, seed):
    """
    Calculate prediction error and confidence-region statistics
    separately for Benign and Infiltration.
    """
    y_true = np.asarray(y_true)
    scores = np.asarray(scores)

    predicted = (scores >= DECISION_THRESHOLD).astype(int)

    rows = []

    for class_label, class_name in [
        (0, "Benign"),
        (1, "Infiltration"),
    ]:
        mask = y_true == class_label

        class_scores = scores[mask]
        class_predictions = predicted[mask]

        if len(class_scores) == 0:
            continue

        if class_label == 0:
            error_mask = class_predictions == 1
            confident_error_mask = class_scores >= HIGH_CONFIDENCE
            correct_mask = class_predictions == 0
        else:
            error_mask = class_predictions == 0
            confident_error_mask = class_scores <= LOW_CONFIDENCE
            correct_mask = class_predictions == 1

        uncertainty_mask = (
            (class_scores >= UNCERTAINTY_LOW)
            & (class_scores <= UNCERTAINTY_HIGH)
        )

        rows.append({
            "direction": direction,
            "variant": variant,
            "seed": seed,
            "dataset": dataset_name,
            "class": class_name,
            "n": len(class_scores),

            "mean_score": float(np.mean(class_scores)),
            "median_score": float(np.median(class_scores)),
            "std_score": float(np.std(class_scores)),

            "error_count": int(error_mask.sum()),
            "error_rate": float(error_mask.mean()),

            "correct_count": int(correct_mask.sum()),
            "correct_rate": float(correct_mask.mean()),

            "uncertain_count": int(uncertainty_mask.sum()),
            "uncertain_rate": float(uncertainty_mask.mean()),

            "confident_error_count": int(
                confident_error_mask.sum()
            ),
            "confident_error_rate": float(
                confident_error_mask.mean()
            ),

            "score_below_0_1_rate": float(
                (class_scores < LOW_CONFIDENCE).mean()
            ),
            "score_above_0_9_rate": float(
                (class_scores >= HIGH_CONFIDENCE).mean()
            ),
        })

    return rows


def calculate_overall_error_regions(y_true, scores, dataset_name,
                                    direction, variant, seed):
    """Calculate overall binary classification metrics."""
    y_true = np.asarray(y_true)
    scores = np.asarray(scores)

    predictions = (scores >= DECISION_THRESHOLD).astype(int)

    benign_mask = y_true == 0
    attack_mask = y_true == 1

    fp = int(((predictions == 1) & benign_mask).sum())
    fn = int(((predictions == 0) & attack_mask).sum())
    tp = int(((predictions == 1) & attack_mask).sum())
    tn = int(((predictions == 0) & benign_mask).sum())

    return {
        "direction": direction,
        "variant": variant,
        "seed": seed,
        "dataset": dataset_name,
        "n": len(y_true),

        "TP": tp,
        "TN": tn,
        "FP": fp,
        "FN": fn,

        "accuracy": float((predictions == y_true).mean()),

        "FPR": float(fp / benign_mask.sum())
        if benign_mask.sum() else np.nan,

        "FNR": float(fn / attack_mask.sum())
        if attack_mask.sum() else np.nan,

        "recall": float(tp / attack_mask.sum())
        if attack_mask.sum() else np.nan,

        "precision": float(tp / (tp + fp))
        if (tp + fp) else np.nan,

        "uncertain_rate": float(
            (
                (scores >= UNCERTAINTY_LOW)
                & (scores <= UNCERTAINTY_HIGH)
            ).mean()
        ),

        "confident_wrong_rate": float(
            (
                ((y_true == 0) & (scores >= HIGH_CONFIDENCE))
                | ((y_true == 1) & (scores <= LOW_CONFIDENCE))
            ).mean()
        ),
    }


def prepare_experiment(source_name, target_name, seed):
    source_path = get_scenario_path(source_name)
    target_path = get_scenario_path(target_name)

    X_source, y_source = load_tcp_sample(
        source_path,
        sample_seed=seed,
    )

    X_target, y_target = load_tcp_sample(
        target_path,
        sample_seed=seed,
    )

    # Align target columns to source feature order.
    X_target = X_target.reindex(columns=X_source.columns)

    # Remove exact raw-vector overlaps before splitting source.
    X_source, y_source, removed = remove_exact_overlaps(
        X_source,
        y_source,
        X_target,
    )

    X_train, X_validation, y_train, y_validation = (
        train_test_split(
            X_source,
            y_source,
            test_size=TEST_SIZE,
            random_state=RANDOM_STATE,
            stratify=y_source,
        )
    )

    return (
        X_train,
        X_validation,
        np.asarray(y_train),
        np.asarray(y_validation),
        X_target,
        np.asarray(y_target),
        removed,
    )


def main():
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    models = build_models()
    base_model = models["XGBoost"]

    class_rows = []
    overall_rows = []

    directions = [
        ("Infil1", "Infil2"),
        ("Infil2", "Infil1"),
    ]

    print("=" * 100)
    print("INFILTRATION SCORE ERROR REGION ANALYSIS")
    print("=" * 100)

    print(f"Sampling seeds: {SAMPLE_SEEDS}")
    print(f"Decision threshold: {DECISION_THRESHOLD}")
    print(
        f"Uncertainty interval: "
        f"[{UNCERTAINTY_LOW}, {UNCERTAINTY_HIGH}]"
    )
    print(
        f"Confident error thresholds: "
        f"Benign >= {HIGH_CONFIDENCE}; "
        f"Infiltration <= {LOW_CONFIDENCE}"
    )

    for source_name, target_name in directions:
        direction = f"{source_name}_to_{target_name}"

        print("\n" + "=" * 100)
        print(direction)
        print("=" * 100)

        for seed in SAMPLE_SEEDS:
            print(f"\nSampling seed: {seed}")

            (
                X_train,
                X_validation,
                y_train,
                y_validation,
                X_target,
                y_target,
                removed,
            ) = prepare_experiment(
                source_name,
                target_name,
                seed,
            )

            print(f"Removed exact source overlaps: {removed}")

            for variant, removed_feature in VARIANTS.items():
                print(f"\nVariant: {variant}")

                if removed_feature is None:
                    feature_columns = list(X_train.columns)
                else:
                    feature_columns = [
                        col for col in X_train.columns
                        if col != removed_feature
                    ]

                X_train_variant = X_train[feature_columns]
                X_validation_variant = X_validation[feature_columns]
                X_target_variant = X_target[feature_columns]

                # Fit imputer only on source training data.
                imputer = SimpleImputer(strategy="median")

                X_train_imputed = imputer.fit_transform(
                    X_train_variant
                )

                X_validation_imputed = imputer.transform(
                    X_validation_variant
                )

                X_target_imputed = imputer.transform(
                    X_target_variant
                )

                # Fresh model for each seed, direction and variant.
                model = build_models()["XGBoost"]

                model.fit(
                    X_train_imputed,
                    y_train,
                )

                source_scores = model.predict_proba(
                    X_validation_imputed
                )[:, 1]

                target_scores = model.predict_proba(
                    X_target_imputed
                )[:, 1]

                datasets = [
                    (
                        "source_validation",
                        y_validation,
                        source_scores,
                    ),
                    (
                        "target",
                        y_target,
                        target_scores,
                    ),
                ]

                for dataset_name, y_true, scores in datasets:
                    class_rows.extend(
                        calculate_class_error_regions(
                            y_true,
                            scores,
                            dataset_name,
                            direction,
                            variant,
                            seed,
                        )
                    )

                    overall_rows.append(
                        calculate_overall_error_regions(
                            y_true,
                            scores,
                            dataset_name,
                            direction,
                            variant,
                            seed,
                        )
                    )

                    print(
                        f"  {dataset_name}: "
                        f"accuracy="
                        f"{((
                            (scores >= DECISION_THRESHOLD).astype(int)
                            == y_true
                        ).mean()):.4f}"
                    )

    class_df = pd.DataFrame(class_rows)
    overall_df = pd.DataFrame(overall_rows)

    class_details_path = (
        OUTPUT_DIR / "class_error_region_details.csv"
    )

    overall_details_path = (
        OUTPUT_DIR / "overall_error_region_details.csv"
    )

    class_summary_path = (
        OUTPUT_DIR / "class_error_region_summary.csv"
    )

    overall_summary_path = (
        OUTPUT_DIR / "overall_error_region_summary.csv"
    )

    class_df.to_csv(class_details_path, index=False)
    overall_df.to_csv(overall_details_path, index=False)

    metrics = [
        "error_rate",
        "correct_rate",
        "uncertain_rate",
        "confident_error_rate",
        "mean_score",
        "median_score",
        "std_score",
    ]

    class_summary = (
        class_df
        .groupby(
            ["direction", "variant", "dataset", "class"],
            as_index=False,
        )[metrics]
        .agg(["mean", "std"])
    )

    class_summary.to_csv(class_summary_path)

    overall_metrics = [
        "accuracy",
        "FPR",
        "FNR",
        "recall",
        "precision",
        "uncertain_rate",
        "confident_wrong_rate",
    ]

    overall_summary = (
        overall_df
        .groupby(
            ["direction", "variant", "dataset"],
        )[overall_metrics]
        .agg(["mean", "std"])
    )

    overall_summary.to_csv(overall_summary_path)

    print("\n" + "=" * 100)
    print("CLASS ERROR REGION SUMMARY")
    print("=" * 100)

    for (direction, variant, dataset), group in class_df.groupby(
        ["direction", "variant", "dataset"]
    ):
        print(f"\n{direction} | {variant} | {dataset}")

        for _, row in group.iterrows():
            print(
                f"  {row['class']:<13} | "
                f"error={row['error_rate']:.4f} | "
                f"uncertain={row['uncertain_rate']:.4f} | "
                f"confident_error="
                f"{row['confident_error_rate']:.4f} | "
                f"median_score={row['median_score']:.4f}"
            )

    print("\n" + "=" * 100)
    print("OVERALL ERROR REGION SUMMARY")
    print("=" * 100)

    for (direction, variant, dataset), group in overall_df.groupby(
        ["direction", "variant", "dataset"]
    ):
        print(f"\n{direction} | {variant} | {dataset}")

        for metric in overall_metrics:
            values = group[metric].dropna()

            if len(values):
                print(
                    f"  {metric:<22}: "
                    f"{values.mean():.4f} ± {values.std(ddof=1):.4f}"
                )

    print("\n" + "=" * 100)
    print("SAVED FILES")
    print("=" * 100)

    print(class_details_path)
    print(overall_details_path)
    print(class_summary_path)
    print(overall_summary_path)


if __name__ == "__main__":
    main()
