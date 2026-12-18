from pathlib import Path
import warnings

import numpy as np
import pandas as pd

from scipy.stats import spearmanr
from sklearn.base import clone
from sklearn.impute import SimpleImputer
from sklearn.model_selection import train_test_split

from evaluate_tcp_sampling_stability import (
    SAMPLE_SEEDS,
    FILES,
    load_tcp_sample,
)
from compare_infiltration_feature_engineering import build_models


# ============================================================
# CONFIGURATION
# ============================================================

ROOT = Path(__file__).resolve().parents[3]

OUTPUT_DIR = (
    ROOT
    / "reports"
    / "behavior_relabeling_v2"
    / "fp_control_correlation_bootstrap"
)

BOOTSTRAP_REPS = 1000
BOOTSTRAP_BASE_SEED = 20261104

FP_THRESHOLD = 0.90
CONTROL_THRESHOLD = 0.50

DIRECTION = ("Infil2", "Infil1")

VARIANTS = [
    "baseline_all_76",
    "without_flow_iat_min",
]

FEATURE_PAIRS = [
    ("Fwd IAT Min", "Fwd IAT Std"),
    ("Fwd IAT Min", "Fwd IAT Total"),
    ("Fwd IAT Min", "Fwd IAT Max"),
    ("Fwd IAT Std", "Fwd IAT Total"),
    ("Fwd IAT Std", "Fwd IAT Max"),
    ("Fwd IAT Total", "Fwd IAT Max"),
    ("Bwd Packets/s", "Flow Packets/s"),
    ("Bwd Packets/s", "Flow Bytes/s"),
    ("Flow Bytes/s", "Flow Packets/s"),
    ("Bwd Packets/s", "Fwd IAT Min"),
    ("Bwd IAT Min", "Bwd IAT Max"),
    ("Bwd IAT Min", "Bwd IAT Total"),
]


# ============================================================
# HELPERS
# ============================================================

def get_attack_probability(model, X):
    """Return probability of class 1 (Infiltration)."""

    probabilities = model.predict_proba(X)
    classes = np.asarray(model.classes_)

    attack_indices = np.flatnonzero(classes == 1)

    if len(attack_indices) != 1:
        raise ValueError(
            f"Cannot identify attack class 1. Model classes: {classes}"
        )

    return probabilities[:, attack_indices[0]]


def remove_exact_overlaps(
    X_source,
    y_source,
    X_target,
    y_target,
):
    """
    Remove exact feature-vector overlaps from both datasets.
    Apply the same masks to the corresponding labels.
    """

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

    source_keep_mask = (
        ~source_hashes.isin(overlap_hashes)
    ).to_numpy()

    target_keep_mask = (
        ~target_hashes.isin(overlap_hashes)
    ).to_numpy()

    X_source_clean = X_source.iloc[
        np.flatnonzero(source_keep_mask)
    ].copy()

    X_target_clean = X_target.iloc[
        np.flatnonzero(target_keep_mask)
    ].copy()

    y_source_clean = np.asarray(y_source)[source_keep_mask]
    y_target_clean = np.asarray(y_target)[target_keep_mask]

    return (
        X_source_clean,
        y_source_clean,
        X_target_clean,
        y_target_clean,
        len(overlap_hashes),
    )


def safe_spearman(x, y):
    """Calculate Spearman correlation, handling missing and constant data."""

    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)

    valid = np.isfinite(x) & np.isfinite(y)

    x = x[valid]
    y = y[valid]

    if len(x) < 3:
        return np.nan

    if np.unique(x).size < 2 or np.unique(y).size < 2:
        return np.nan

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        result = spearmanr(x, y)

    return float(result.statistic)


def bootstrap_spearman(
    x,
    y,
    repetitions,
    rng,
):
    """
    Non-parametric bootstrap of Spearman correlation.

    Each bootstrap sample has the same size as the original group.
    """

    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)

    valid = np.isfinite(x) & np.isfinite(y)

    x = x[valid]
    y = y[valid]

    point_estimate = safe_spearman(x, y)

    if len(x) < 3 or not np.isfinite(point_estimate):
        return {
            "n": len(x),
            "rho": point_estimate,
            "ci_low": np.nan,
            "ci_high": np.nan,
            "bootstrap_values": np.array([], dtype=float),
        }

    n = len(x)
    bootstrap_values = np.full(
        repetitions,
        np.nan,
        dtype=float,
    )

    for i in range(repetitions):
        indices = rng.integers(
            low=0,
            high=n,
            size=n,
        )

        bootstrap_values[i] = safe_spearman(
            x[indices],
            y[indices],
        )

    valid_bootstrap = bootstrap_values[
        np.isfinite(bootstrap_values)
    ]

    if len(valid_bootstrap) == 0:
        ci_low = np.nan
        ci_high = np.nan
    else:
        ci_low, ci_high = np.percentile(
            valid_bootstrap,
            [2.5, 97.5],
        )

    return {
        "n": n,
        "rho": point_estimate,
        "ci_low": float(ci_low),
        "ci_high": float(ci_high),
        "bootstrap_values": valid_bootstrap,
    }


def make_rng(seed, variant_index, sample_index, pair_index, group_index):
    """Create deterministic independent RNG streams."""

    sequence = np.random.SeedSequence(
        [
            BOOTSTRAP_BASE_SEED,
            int(seed),
            int(variant_index),
            int(sample_index),
            int(pair_index),
            int(group_index),
        ]
    )

    return np.random.default_rng(sequence)


def get_model():
    models = build_models()

    if "XGBoost" not in models:
        raise KeyError(
            "build_models() does not contain an 'XGBoost' model. "
            f"Available models: {list(models.keys())}"
        )

    return clone(models["XGBoost"])


# ============================================================
# MAIN EXPERIMENT
# ============================================================

def main():

    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    source_name, target_name = DIRECTION

    source_path = FILES[source_name]
    target_path = FILES[target_name]

    detail_rows = []

    print("=" * 100)
    print("INFILTRATION FP VS CONTROL CORRELATION BOOTSTRAP")
    print("=" * 100)

    print(f"Direction: {source_name} -> {target_name}")
    print(f"Bootstrap repetitions: {BOOTSTRAP_REPS}")
    print(f"Sampling seeds: {list(SAMPLE_SEEDS)}")
    print(f"Variants: {VARIANTS}")
    print(f"Feature pairs: {len(FEATURE_PAIRS)}")
    print(f"Output: {OUTPUT_DIR}")

    print("\nLoading XGBoost model configuration...")

    for sample_index, sample_seed in enumerate(SAMPLE_SEEDS):

        print("\n" + "=" * 100)
        print(f"Sampling seed: {sample_seed}")
        print("=" * 100)

        X_source, y_source = load_tcp_sample(
            source_path,
            sample_seed,
        )

        X_target, y_target = load_tcp_sample(
            target_path,
            sample_seed,
        )

        (
            X_source,
            y_source,
            X_target,
            y_target,
            overlap_count,
        ) = remove_exact_overlaps(
            X_source,
            y_source,
            X_target,
            y_target,
        )

        print(f"Exact overlapping rows removed: {overlap_count}")
        print(f"Source rows remaining: {len(X_source)}")
        print(f"Target rows remaining: {len(X_target)}")

        if len(X_source) != len(y_source):
            raise ValueError("Source feature/label length mismatch.")

        if len(X_target) != len(y_target):
            raise ValueError("Target feature/label length mismatch.")

        X_train, X_validation, y_train, y_validation = (
            train_test_split(
                X_source,
                y_source,
                test_size=0.20,
                random_state=42,
                stratify=y_source,
            )
        )

        # The target labels are used only to select true benign flows.
        target_benign_mask = np.asarray(y_target) == 0

        for variant_index, variant in enumerate(VARIANTS):

            print(f"\nVariant: {variant}")

            if variant == "baseline_all_76":
                feature_columns = list(X_train.columns)

            elif variant == "without_flow_iat_min":
                feature_columns = [
                    column
                    for column in X_train.columns
                    if column != "Flow IAT Min"
                ]

            else:
                raise ValueError(f"Unknown variant: {variant}")

            if not feature_columns:
                raise ValueError("No features remain for model training.")

            X_train_variant = X_train[feature_columns]
            X_target_variant = X_target[feature_columns]

            # Fit imputation on source training data only.
            imputer = SimpleImputer(strategy="median")

            X_train_imputed = imputer.fit_transform(
                X_train_variant
            )

            X_target_imputed = imputer.transform(
                X_target_variant
            )

            model = get_model()

            model.fit(
                X_train_imputed,
                y_train,
            )

            target_scores = get_attack_probability(
                model,
                X_target_imputed,
            )

            # Select only true benign target flows.
            fp_mask = (
                target_benign_mask
                & (target_scores >= FP_THRESHOLD)
            )

            control_mask = (
                target_benign_mask
                & (target_scores < CONTROL_THRESHOLD)
            )

            X_fp = X_target.loc[fp_mask].copy()
            X_control = X_target.loc[control_mask].copy()

            print(f"Confident FP rows: {len(X_fp)}")
            print(f"Benign Control rows: {len(X_control)}")

            if len(X_fp) < 20 or len(X_control) < 20:
                print(
                    "WARNING: one of the groups has fewer than 20 rows. "
                    "Skipping this variant."
                )
                continue

            for pair_index, (feature_a, feature_b) in enumerate(
                FEATURE_PAIRS
            ):

                if (
                    feature_a not in X_fp.columns
                    or feature_b not in X_fp.columns
                ):
                    print(
                        f"Skipping unavailable pair: "
                        f"{feature_a} / {feature_b}"
                    )
                    continue

                fp_result = bootstrap_spearman(
                    X_fp[feature_a].to_numpy(),
                    X_fp[feature_b].to_numpy(),
                    BOOTSTRAP_REPS,
                    make_rng(
                        sample_seed,
                        variant_index,
                        sample_index,
                        pair_index,
                        0,
                    ),
                )

                control_result = bootstrap_spearman(
                    X_control[feature_a].to_numpy(),
                    X_control[feature_b].to_numpy(),
                    BOOTSTRAP_REPS,
                    make_rng(
                        sample_seed,
                        variant_index,
                        sample_index,
                        pair_index,
                        1,
                    ),
                )

                rho_fp = fp_result["rho"]
                rho_control = control_result["rho"]

                delta_rho = (
                    rho_fp - rho_control
                    if np.isfinite(rho_fp)
                    and np.isfinite(rho_control)
                    else np.nan
                )

                fp_boot = fp_result["bootstrap_values"]
                control_boot = control_result["bootstrap_values"]

                valid_repetitions = min(
                    len(fp_boot),
                    len(control_boot),
                )

                if valid_repetitions > 0:
                    # The two groups are independently resampled.
                    delta_boot = (
                        fp_boot[:valid_repetitions]
                        - control_boot[:valid_repetitions]
                    )

                    delta_ci_low, delta_ci_high = np.percentile(
                        delta_boot,
                        [2.5, 97.5],
                    )

                    probability_positive = np.mean(
                        delta_boot > 0
                    )

                    probability_negative = np.mean(
                        delta_boot < 0
                    )

                    probability_zero = np.mean(
                        delta_boot == 0
                    )

                else:
                    delta_ci_low = np.nan
                    delta_ci_high = np.nan
                    probability_positive = np.nan
                    probability_negative = np.nan
                    probability_zero = np.nan

                ci_excludes_zero_positive = (
                    np.isfinite(delta_ci_low)
                    and delta_ci_low > 0
                )

                ci_excludes_zero_negative = (
                    np.isfinite(delta_ci_high)
                    and delta_ci_high < 0
                )

                detail_rows.append(
                    {
                        "direction": f"{source_name}->{target_name}",
                        "sampling_seed": sample_seed,
                        "variant": variant,
                        "feature_a": feature_a,
                        "feature_b": feature_b,
                        "n_fp": fp_result["n"],
                        "n_control": control_result["n"],
                        "rho_fp": rho_fp,
                        "rho_fp_ci_low": fp_result["ci_low"],
                        "rho_fp_ci_high": fp_result["ci_high"],
                        "rho_control": rho_control,
                        "rho_control_ci_low": control_result["ci_low"],
                        "rho_control_ci_high": control_result["ci_high"],
                        "delta_rho_fp_minus_control": delta_rho,
                        "delta_ci95_low": delta_ci_low,
                        "delta_ci95_high": delta_ci_high,
                        "bootstrap_prob_delta_positive": probability_positive,
                        "bootstrap_prob_delta_negative": probability_negative,
                        "bootstrap_prob_delta_zero": probability_zero,
                        "ci_excludes_zero_positive": ci_excludes_zero_positive,
                        "ci_excludes_zero_negative": ci_excludes_zero_negative,
                        "valid_bootstrap_repetitions": valid_repetitions,
                    }
                )

                print(
                    f"  {feature_a} | {feature_b}: "
                    f"FP rho={rho_fp:.3f}, "
                    f"Control rho={rho_control:.3f}, "
                    f"Delta={delta_rho:+.3f}, "
                    f"95% CI=[{delta_ci_low:+.3f}, "
                    f"{delta_ci_high:+.3f}]"
                )

    # ========================================================
    # SAVE DETAIL RESULTS
    # ========================================================

    details = pd.DataFrame(detail_rows)

    if details.empty:
        raise RuntimeError(
            "No bootstrap results were generated. "
            "Check the input data and group selection."
        )

    details_path = (
        OUTPUT_DIR
        / "bootstrap_correlation_details.csv"
    )

    details.to_csv(
        details_path,
        index=False,
    )

    # ========================================================
    # SUMMARY ACROSS SAMPLING SEEDS
    # ========================================================

    summary_rows = []

    group_columns = [
        "variant",
        "feature_a",
        "feature_b",
    ]

    for keys, group in details.groupby(
        group_columns,
        dropna=False,
    ):

        variant, feature_a, feature_b = keys

        valid = group.dropna(
            subset=[
                "delta_rho_fp_minus_control",
                "delta_ci95_low",
                "delta_ci95_high",
            ]
        )

        if valid.empty:
            continue

        summary_rows.append(
            {
                "variant": variant,
                "feature_a": feature_a,
                "feature_b": feature_b,
                "n_sampling_seeds": len(valid),
                "median_rho_fp": valid["rho_fp"].median(),
                "median_rho_control": valid["rho_control"].median(),
                "median_delta_rho": valid[
                    "delta_rho_fp_minus_control"
                ].median(),
                "median_delta_ci95_low": valid[
                    "delta_ci95_low"
                ].median(),
                "median_delta_ci95_high": valid[
                    "delta_ci95_high"
                ].median(),
                "seeds_ci_excludes_zero_positive": int(
                    valid["ci_excludes_zero_positive"].sum()
                ),
                "seeds_ci_excludes_zero_negative": int(
                    valid["ci_excludes_zero_negative"].sum()
                ),
                "seeds_delta_positive": int(
                    (valid["delta_rho_fp_minus_control"] > 0).sum()
                ),
                "seeds_delta_negative": int(
                    (valid["delta_rho_fp_minus_control"] < 0).sum()
                ),
                "median_bootstrap_prob_delta_positive": valid[
                    "bootstrap_prob_delta_positive"
                ].median(),
                "median_bootstrap_prob_delta_negative": valid[
                    "bootstrap_prob_delta_negative"
                ].median(),
            }
        )

    summary = pd.DataFrame(summary_rows)

    summary_path = (
        OUTPUT_DIR
        / "bootstrap_correlation_summary.csv"
    )

    summary.to_csv(
        summary_path,
        index=False,
    )

    # ========================================================
    # PRINT SUMMARY
    # ========================================================

    print("\n" + "=" * 100)
    print("BOOTSTRAP SUMMARY")
    print("=" * 100)

    if not summary.empty:
        display_columns = [
            "variant",
            "feature_a",
            "feature_b",
            "median_delta_rho",
            "median_delta_ci95_low",
            "median_delta_ci95_high",
            "seeds_ci_excludes_zero_positive",
            "seeds_ci_excludes_zero_negative",
            "seeds_delta_positive",
            "seeds_delta_negative",
        ]

        print(
            summary[display_columns].to_string(
                index=False,
            )
        )

    print("\n" + "=" * 100)
    print("FILES SAVED")
    print("=" * 100)

    print(details_path)
    print(summary_path)

    print("\nExperiment completed successfully.")


if __name__ == "__main__":
    main()
