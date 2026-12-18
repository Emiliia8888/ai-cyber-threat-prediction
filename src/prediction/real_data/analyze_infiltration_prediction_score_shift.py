
from pathlib import Path
import sys
import warnings

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from scipy.stats import ks_2samp
from sklearn.impute import SimpleImputer
from sklearn.model_selection import train_test_split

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
    / "prediction_score_shift"
)

PLOT_DIR = OUTPUT_DIR / "plots"

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
PLOT_DIR.mkdir(parents=True, exist_ok=True)

TEST_SIZE = 0.20
SPLIT_RANDOM_STATE = 42

VARIANTS = {
    "baseline_all_76": [],
    "without_flow_iat_min": ["Flow IAT Min"],
}

CLASS_NAMES = {
    0: "Benign",
    1: "Infiltration",
}

DOMAINS = [
    "source_validation",
    "target",
]


# ---------------------------------------------------------
# Helpers
# ---------------------------------------------------------

def get_scenario_path(name: str) -> Path:
    if name not in FILES:
        raise KeyError(
            f"{name} not found in FILES. "
            f"Available keys: {list(FILES.keys())}"
        )

    return Path(FILES[name]).expanduser()


def remove_exact_overlaps(
    X_source: pd.DataFrame,
    y_source: np.ndarray,
    X_target: pd.DataFrame,
):
    """
    Remove source rows whose complete raw feature vectors
    also occur in the target sample.

    Hashing is performed before feature ablation.
    """

    source_hashes = pd.util.hash_pandas_object(
        X_source,
        index=False,
    )

    target_hashes = pd.util.hash_pandas_object(
        X_target,
        index=False,
    )

    target_hash_set = set(
        target_hashes.tolist()
    )

    overlap_mask = source_hashes.isin(
        target_hash_set
    )

    keep_mask = ~overlap_mask

    removed = int(overlap_mask.sum())

    X_source_clean = (
        X_source.loc[keep_mask]
        .reset_index(drop=True)
    )

    y_source_clean = np.asarray(y_source)[
        keep_mask.to_numpy()
    ]

    return (
        X_source_clean,
        y_source_clean,
        removed,
    )


def distribution_statistics(
    probabilities: np.ndarray,
):
    probabilities = np.asarray(
        probabilities,
        dtype=float,
    )

    return {
        "n": int(len(probabilities)),
        "mean": float(np.mean(probabilities)),
        "std": float(np.std(probabilities)),
        "min": float(np.min(probabilities)),
        "p05": float(np.quantile(probabilities, 0.05)),
        "p25": float(np.quantile(probabilities, 0.25)),
        "median": float(np.median(probabilities)),
        "p75": float(np.quantile(probabilities, 0.75)),
        "p95": float(np.quantile(probabilities, 0.95)),
        "p99": float(np.quantile(probabilities, 0.99)),
        "max": float(np.max(probabilities)),
    }


def append_distribution_row(
    rows,
    direction,
    seed,
    variant,
    domain,
    class_label,
    probabilities,
):
    row = {
        "direction": direction,
        "sampling_seed": seed,
        "variant": variant,
        "domain": domain,
        "class_label": int(class_label),
        "class_name": CLASS_NAMES[int(class_label)],
    }

    row.update(
        distribution_statistics(probabilities)
    )

    rows.append(row)


def plot_score_distributions(
    direction,
    variant,
    scores,
):
    """
    Plot pooled score distributions across sampling seeds.

    Each panel compares source validation and target scores
    for one true class.
    """

    fig, axes = plt.subplots(
        1,
        2,
        figsize=(13, 5),
        sharex=True,
    )

    for ax, class_label in zip(
        axes,
        [0, 1],
    ):
        source_values = np.concatenate(
            scores[class_label]["source_validation"]
        )

        target_values = np.concatenate(
            scores[class_label]["target"]
        )

        ax.hist(
            source_values,
            bins=50,
            range=(0, 1),
            density=True,
            alpha=0.55,
            label="Source validation",
        )

        ax.hist(
            target_values,
            bins=50,
            range=(0, 1),
            density=True,
            alpha=0.55,
            label="Target",
        )

        ax.set_title(
            CLASS_NAMES[class_label]
        )

        ax.set_xlabel(
            "Predicted probability of Infiltration"
        )

        ax.set_ylabel(
            "Density"
        )

        ax.set_xlim(0, 1)
        ax.legend()
        ax.grid(
            True,
            alpha=0.2,
        )

    fig.suptitle(
        f"{direction} | {variant}",
        fontsize=13,
    )

    fig.tight_layout()

    safe_direction = direction.lower()

    plot_path = (
        PLOT_DIR
        / f"{safe_direction}_{variant}.png"
    )

    fig.savefig(
        plot_path,
        dpi=160,
        bbox_inches="tight",
    )

    plt.close(fig)

    print(f"Saved plot: {plot_path}")


# ---------------------------------------------------------
# Main experiment
# ---------------------------------------------------------

def main():

    print("\n" + "=" * 100)
    print("INFILTRATION PREDICTION SCORE SHIFT ANALYSIS")
    print("=" * 100)

    scenarios = {
        "Infil1": get_scenario_path("Infil1"),
        "Infil2": get_scenario_path("Infil2"),
    }

    directions = [
        ("Infil1", "Infil2"),
        ("Infil2", "Infil1"),
    ]

    distribution_rows = []
    ks_rows = []

    for source_name, target_name in directions:

        direction = (
            f"{source_name}_to_{target_name}"
        )

        print("\n" + "=" * 100)
        print(
            f"{source_name} -> {target_name}"
        )
        print("=" * 100)

        source_path = scenarios[source_name]
        target_path = scenarios[target_name]

        # Store probabilities for plots across all seeds.
        pooled_scores = {
            variant: {
                0: {
                    "source_validation": [],
                    "target": [],
                },
                1: {
                    "source_validation": [],
                    "target": [],
                },
            }
            for variant in VARIANTS
        }

        for seed in SAMPLE_SEEDS:

            print(f"\nSampling seed: {seed}")

            X_source, y_source = load_tcp_sample(
                source_path,
                seed,
            )

            X_target, y_target = load_tcp_sample(
                target_path,
                seed,
            )

            X_source = (
                X_source.copy()
                .reset_index(drop=True)
            )

            X_target = (
                X_target.copy()
                .reset_index(drop=True)
            )

            y_source = np.asarray(y_source)
            y_target = np.asarray(y_target)

            # Remove exact overlaps before splitting.
            (
                X_source,
                y_source,
                removed,
            ) = remove_exact_overlaps(
                X_source,
                y_source,
                X_target,
            )

            print(
                f"Removed exact source overlaps: {removed}"
            )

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

                X_train_variant = X_train.drop(
                    columns=removed_features,
                    errors="ignore",
                )

                X_validation_variant = (
                    X_validation.drop(
                        columns=removed_features,
                        errors="ignore",
                    )
                )

                X_target_variant = X_target.drop(
                    columns=removed_features,
                    errors="ignore",
                )

                feature_columns = list(
                    X_train_variant.columns
                )

                X_validation_variant = (
                    X_validation_variant[
                        feature_columns
                    ]
                )

                X_target_variant = (
                    X_target_variant[
                        feature_columns
                    ]
                )

                # Fit imputer on source training data only.
                imputer = SimpleImputer(
                    strategy="median"
                )

                X_train_processed = (
                    imputer.fit_transform(
                        X_train_variant
                    )
                )

                X_validation_processed = (
                    imputer.transform(
                        X_validation_variant
                    )
                )

                X_target_processed = (
                    imputer.transform(
                        X_target_variant
                    )
                )

                model = build_models()["XGBoost"]

                model.fit(
                    X_train_processed,
                    y_train,
                )

                source_probabilities = (
                    model.predict_proba(
                        X_validation_processed
                    )[:, 1]
                )

                target_probabilities = (
                    model.predict_proba(
                        X_target_processed
                    )[:, 1]
                )

                print(
                    "Source validation scores calculated."
                )

                print(
                    "Target scores calculated."
                )

                # -------------------------------------------------
                # Analyze each true class separately.
                # -------------------------------------------------

                for class_label in [0, 1]:

                    source_class_scores = (
                        source_probabilities[
                            y_validation == class_label
                        ]
                    )

                    target_class_scores = (
                        target_probabilities[
                            y_target == class_label
                        ]
                    )

                    # Save distribution statistics.
                    append_distribution_row(
                        distribution_rows,
                        direction,
                        seed,
                        variant_name,
                        "source_validation",
                        class_label,
                        source_class_scores,
                    )

                    append_distribution_row(
                        distribution_rows,
                        direction,
                        seed,
                        variant_name,
                        "target",
                        class_label,
                        target_class_scores,
                    )

                    # Compare source and target distributions.
                    ks_result = ks_2samp(
                        source_class_scores,
                        target_class_scores,
                        alternative="two-sided",
                        method="auto",
                    )

                    source_stats = (
                        distribution_statistics(
                            source_class_scores
                        )
                    )

                    target_stats = (
                        distribution_statistics(
                            target_class_scores
                        )
                    )

                    ks_rows.append({
                        "direction": direction,
                        "sampling_seed": seed,
                        "variant": variant_name,
                        "class_label": class_label,
                        "class_name": CLASS_NAMES[class_label],
                        "ks_statistic": float(
                            ks_result.statistic
                        ),
                        "ks_pvalue": float(
                            ks_result.pvalue
                        ),
                        "source_mean": source_stats["mean"],
                        "target_mean": target_stats["mean"],
                        "mean_difference": (
                            target_stats["mean"]
                            - source_stats["mean"]
                        ),
                        "source_median": source_stats["median"],
                        "target_median": target_stats["median"],
                        "median_difference": (
                            target_stats["median"]
                            - source_stats["median"]
                        ),
                        "source_p95": source_stats["p95"],
                        "target_p95": target_stats["p95"],
                        "p95_difference": (
                            target_stats["p95"]
                            - source_stats["p95"]
                        ),
                    })

                    pooled_scores[variant_name][
                        class_label
                    ]["source_validation"].append(
                        source_class_scores
                    )

                    pooled_scores[variant_name][
                        class_label
                    ]["target"].append(
                        target_class_scores
                    )

                    print(
                        f"  {CLASS_NAMES[class_label]:12s} | "
                        f"source median="
                        f"{source_stats['median']:.4f} | "
                        f"target median="
                        f"{target_stats['median']:.4f} | "
                        f"KS D={ks_result.statistic:.4f}"
                    )

        # Create one plot per feature variant and direction.
        for variant_name in VARIANTS:

            plot_score_distributions(
                direction,
                variant_name,
                pooled_scores[variant_name],
            )

    # ---------------------------------------------------------
    # Save detailed CSV files
    # ---------------------------------------------------------

    distribution_df = pd.DataFrame(
        distribution_rows
    )

    ks_df = pd.DataFrame(
        ks_rows
    )

    distribution_path = (
        OUTPUT_DIR
        / "score_distribution_details.csv"
    )

    ks_path = (
        OUTPUT_DIR
        / "score_distribution_ks_details.csv"
    )

    distribution_df.to_csv(
        distribution_path,
        index=False,
    )

    ks_df.to_csv(
        ks_path,
        index=False,
    )

    # ---------------------------------------------------------
    # Summary of distributions across seeds
    # ---------------------------------------------------------

    distribution_metrics = [
        "mean",
        "std",
        "median",
        "p05",
        "p25",
        "p75",
        "p95",
        "p99",
    ]

    distribution_summary = (
        distribution_df
        .groupby(
            [
                "direction",
                "variant",
                "domain",
                "class_name",
            ]
        )[distribution_metrics]
        .agg(["mean", "std"])
        .reset_index()
    )

    distribution_summary_path = (
        OUTPUT_DIR
        / "score_distribution_summary.csv"
    )

    distribution_summary.to_csv(
        distribution_summary_path,
        index=False,
    )

    # ---------------------------------------------------------
    # Summary of source-target KS differences
    # ---------------------------------------------------------

    ks_metrics = [
        "ks_statistic",
        "mean_difference",
        "median_difference",
        "p95_difference",
    ]

    ks_summary = (
        ks_df
        .groupby(
            [
                "direction",
                "variant",
                "class_name",
            ]
        )[ks_metrics]
        .agg(["mean", "std"])
        .reset_index()
    )

    ks_summary_path = (
        OUTPUT_DIR
        / "score_distribution_ks_summary.csv"
    )

    ks_summary.to_csv(
        ks_summary_path,
        index=False,
    )

    # ---------------------------------------------------------
    # Readable console summary
    # ---------------------------------------------------------

    print("\n" + "=" * 100)
    print("SCORE DISTRIBUTION SUMMARY")
    print("=" * 100)

    for direction in ks_df["direction"].unique():

        print(f"\n{direction}")

        direction_data = ks_df[
            ks_df["direction"] == direction
        ]

        for variant in VARIANTS:

            print(f"\n  {variant}")

            variant_data = direction_data[
                direction_data["variant"] == variant
            ]

            for class_name in [
                "Benign",
                "Infiltration",
            ]:

                subset = variant_data[
                    variant_data["class_name"]
                    == class_name
                ]

                print(
                    f"\n    {class_name}"
                )

                for metric in [
                    "ks_statistic",
                    "mean_difference",
                    "median_difference",
                    "p95_difference",
                ]:

                    mean_value = subset[metric].mean()
                    std_value = subset[metric].std()

                    print(
                        f"      {metric:22s}: "
                        f"{mean_value:.5f} ± {std_value:.5f}"
                    )

    print("\n" + "=" * 100)
    print("Saved files:")
    print(distribution_path)
    print(ks_path)
    print(distribution_summary_path)
    print(ks_summary_path)
    print(PLOT_DIR)
    print("=" * 100)


if __name__ == "__main__":
    main()
