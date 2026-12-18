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

from analyze_infiltration_fp_control_correlations import (
    FEATURE_PAIRS,
    VARIANTS,
    DIRECTION,
    FP_THRESHOLD,
    CONTROL_THRESHOLD,
    remove_exact_overlaps,
    filter_labels,
    get_attack_probability,
)

warnings.filterwarnings("ignore", category=RuntimeWarning)

ROOT = Path(__file__).resolve().parents[3]
SOURCE_RESULTS = (
    ROOT / "reports" / "behavior_relabeling_v2"
    / "fp_control_correlations"
)
OUTPUT_DIR = (
    ROOT / "reports" / "behavior_relabeling_v2"
    / "fp_control_correlation_inference"
)

BOOTSTRAP_REPS = 2000
PERMUTATION_REPS = 2000
BASE_RANDOM_STATE = 20261104


def spearman_value(x, y):
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)

    valid = np.isfinite(x) & np.isfinite(y)
    x = x[valid]
    y = y[valid]

    if len(x) < 10:
        return np.nan

    if np.unique(x).size < 2 or np.unique(y).size < 2:
        return np.nan

    return float(spearmanr(x, y).statistic)


def balanced_inference(x_fp, y_fp, x_control, y_control, rng):
    """
    Use all valid FP observations and an equally sized random
    control subsample. Bootstrap and permutation inference are
    conditional on this balanced sample.
    """
    fp = np.column_stack([x_fp, y_fp]).astype(float)
    control = np.column_stack([x_control, y_control]).astype(float)

    fp = fp[np.isfinite(fp).all(axis=1)]
    control = control[np.isfinite(control).all(axis=1)]

    n = min(len(fp), len(control))

    if n < 10:
        return {
            "n_balanced": n,
            "rho_fp_balanced": np.nan,
            "rho_control_balanced": np.nan,
            "delta_rho_balanced": np.nan,
            "bootstrap_ci_lower": np.nan,
            "bootstrap_ci_upper": np.nan,
            "permutation_p_value": np.nan,
        }

    # FP is normally the smaller group. If not, subsample it too.
    if len(fp) > n:
        fp = fp[rng.choice(len(fp), size=n, replace=False)]

    control = control[
        rng.choice(len(control), size=n, replace=False)
    ]

    rho_fp = spearman_value(fp[:, 0], fp[:, 1])
    rho_control = spearman_value(control[:, 0], control[:, 1])
    observed_delta = rho_fp - rho_control

    if not np.isfinite(observed_delta):
        return {
            "n_balanced": n,
            "rho_fp_balanced": rho_fp,
            "rho_control_balanced": rho_control,
            "delta_rho_balanced": observed_delta,
            "bootstrap_ci_lower": np.nan,
            "bootstrap_ci_upper": np.nan,
            "permutation_p_value": np.nan,
        }

    # Independent, equal-size bootstrap within each group.
    bootstrap_deltas = []

    for _ in range(BOOTSTRAP_REPS):
        fp_idx = rng.integers(0, n, size=n)
        control_idx = rng.integers(0, n, size=n)

        boot_fp = spearman_value(
            fp[fp_idx, 0], fp[fp_idx, 1]
        )
        boot_control = spearman_value(
            control[control_idx, 0],
            control[control_idx, 1],
        )

        if np.isfinite(boot_fp) and np.isfinite(boot_control):
            bootstrap_deltas.append(boot_fp - boot_control)

    if bootstrap_deltas:
        ci_lower, ci_upper = np.percentile(
            bootstrap_deltas, [2.5, 97.5]
        )
    else:
        ci_lower, ci_upper = np.nan, np.nan

    # Supplementary permutation test.
    # This tests exchangeability of the paired observations,
    # a stronger null than equality of Spearman correlations.
    pooled = np.vstack([fp, control])
    permutation_deltas = []

    for _ in range(PERMUTATION_REPS):
        selected = rng.choice(
            len(pooled), size=2 * n, replace=False
        )
        shuffled = pooled[selected]
        perm_fp = shuffled[:n]
        perm_control = shuffled[n:]

        perm_rho_fp = spearman_value(
            perm_fp[:, 0], perm_fp[:, 1]
        )
        perm_rho_control = spearman_value(
            perm_control[:, 0], perm_control[:, 1]
        )

        if np.isfinite(perm_rho_fp) and np.isfinite(perm_rho_control):
            permutation_deltas.append(
                perm_rho_fp - perm_rho_control
            )

    if permutation_deltas:
        permutation_deltas = np.asarray(permutation_deltas)
        p_value = (
            1 + np.sum(
                np.abs(permutation_deltas) >= abs(observed_delta)
            )
        ) / (len(permutation_deltas) + 1)
    else:
        p_value = np.nan

    return {
        "n_balanced": n,
        "rho_fp_balanced": rho_fp,
        "rho_control_balanced": rho_control,
        "delta_rho_balanced": observed_delta,
        "bootstrap_ci_lower": float(ci_lower),
        "bootstrap_ci_upper": float(ci_upper),
        "permutation_p_value": float(p_value),
    }


def holm_adjust(p_values):
    """Holm-Bonferroni adjustment, preserving NaN positions."""
    p_values = np.asarray(p_values, dtype=float)
    adjusted = np.full(len(p_values), np.nan)

    valid_indices = np.flatnonzero(np.isfinite(p_values))
    if len(valid_indices) == 0:
        return adjusted

    order = valid_indices[
        np.argsort(p_values[valid_indices])
    ]
    m = len(order)
    running_max = 0.0

    for rank, index in enumerate(order):
        candidate = (m - rank) * p_values[index]
        running_max = max(running_max, candidate)
        adjusted[index] = min(running_max, 1.0)

    return adjusted


def main():
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    expected_metrics = pd.read_csv(
        SOURCE_RESULTS / "group_metrics.csv"
    )

    source_name, target_name = DIRECTION
    source_path = FILES[source_name]
    target_path = FILES[target_name]

    model_template = build_models()["XGBoost"]

    inference_rows = []
    reproduced_metrics = []

    print("=" * 90)
    print("FP VS CONTROL: BALANCED BOOTSTRAP AND PERMUTATION INFERENCE")
    print("=" * 90)
    print(f"Direction: {source_name} -> {target_name}")
    print(f"Seeds: {SAMPLE_SEEDS}")
    print(f"Bootstrap repetitions: {BOOTSTRAP_REPS}")
    print(f"Permutation repetitions: {PERMUTATION_REPS}")
    print(f"Output: {OUTPUT_DIR}")

    for seed_index, seed in enumerate(SAMPLE_SEEDS):
        print(f"\nSampling seed: {seed}")

        X_source, y_source = load_tcp_sample(source_path, seed)
        X_target, y_target = load_tcp_sample(target_path, seed)

        (
            X_source,
            X_target,
            overlap_count,
            source_keep_mask,
            target_keep_mask,
        ) = remove_exact_overlaps(X_source, X_target)

        y_source = filter_labels(y_source, source_keep_mask)
        y_target = filter_labels(y_target, target_keep_mask)

        X_train, _, y_train, _ = train_test_split(
            X_source,
            y_source,
            test_size=0.20,
            random_state=42,
            stratify=y_source,
        )

        imputer = SimpleImputer(strategy="median")
        X_train_imp = pd.DataFrame(
            imputer.fit_transform(X_train),
            columns=X_train.columns,
            index=X_train.index,
        )
        X_target_imp = pd.DataFrame(
            imputer.transform(X_target),
            columns=X_target.columns,
            index=X_target.index,
        )

        for variant_index, variant in enumerate(VARIANTS):
            print(f"  Variant: {variant}")

            if variant == "baseline_all_76":
                selected_features = list(X_train.columns)
            elif variant == "without_flow_iat_min":
                selected_features = [
                    c for c in X_train.columns
                    if c != "Flow IAT Min"
                ]
            else:
                raise ValueError(f"Unknown variant: {variant}")

            model = clone(model_template)
            model.fit(
                X_train_imp[selected_features],
                y_train,
            )

            scores = get_attack_probability(
                model,
                X_target_imp[selected_features],
            )

            target_labels = np.asarray(y_target)
            benign_mask = target_labels == 0

            fp_mask = benign_mask & (scores >= FP_THRESHOLD)
            control_mask = benign_mask & (
                scores < CONTROL_THRESHOLD
            )

            X_fp = X_target.loc[fp_mask].copy()
            X_control = X_target.loc[control_mask].copy()

            reproduced_metrics.append({
                "seed": seed,
                "variant": variant,
                "fp_count": len(X_fp),
                "control_count": len(X_control),
                "fp_threshold": FP_THRESHOLD,
                "control_threshold": CONTROL_THRESHOLD,
            })

            print(
                f"    FP={len(X_fp)}, "
                f"Control={len(X_control)}, "
                f"overlap hashes={overlap_count}"
            )

            rng = np.random.default_rng(
                BASE_RANDOM_STATE
                + seed * 100
                + variant_index
            )

            for pair_index, (feature_a, feature_b) in enumerate(
                FEATURE_PAIRS
            ):
                if (
                    feature_a not in X_fp.columns
                    or feature_b not in X_fp.columns
                ):
                    continue

                pair_rng = np.random.default_rng(
                    BASE_RANDOM_STATE
                    + seed * 10000
                    + variant_index * 1000
                    + pair_index
                )

                result = balanced_inference(
                    X_fp[feature_a].to_numpy(),
                    X_fp[feature_b].to_numpy(),
                    X_control[feature_a].to_numpy(),
                    X_control[feature_b].to_numpy(),
                    pair_rng,
                )

                inference_rows.append({
                    "seed": seed,
                    "variant": variant,
                    "feature_a": feature_a,
                    "feature_b": feature_b,
                    **result,
                })

    reproduced = pd.DataFrame(reproduced_metrics)
    reproduced = reproduced.sort_values(
        ["seed", "variant"]
    ).reset_index(drop=True)

    expected = expected_metrics.sort_values(
        ["seed", "variant"]
    ).reset_index(drop=True)

    check_columns = [
        "seed", "variant", "fp_count", "control_count",
        "fp_threshold", "control_threshold",
    ]

    if not reproduced[check_columns].equals(
        expected[check_columns]
    ):
        comparison = reproduced[check_columns].merge(
            expected[check_columns],
            on=["seed", "variant"],
            how="outer",
            suffixes=("_new", "_original"),
        )
        comparison.to_csv(
            OUTPUT_DIR / "reproduction_mismatch.csv",
            index=False,
        )
        raise RuntimeError(
            "Reproduced FP/control counts do not match the "
            "original group_metrics.csv. See reproduction_mismatch.csv"
        )

    print("\nReproduction check: PASSED")
    print("All FP/control counts and thresholds match the original CSV.")

    results = pd.DataFrame(inference_rows)

    results["holm_adjusted_p_value"] = holm_adjust(
        results["permutation_p_value"].to_numpy()
    )

    results["bootstrap_ci_excludes_zero"] = (
        (results["bootstrap_ci_lower"] > 0)
        | (results["bootstrap_ci_upper"] < 0)
    )

    results["permutation_significant_holm_05"] = (
        results["holm_adjusted_p_value"] < 0.05
    )

    results.to_csv(
        OUTPUT_DIR / "inference_by_seed.csv",
        index=False,
    )

    summary = (
        results.groupby(
            ["variant", "feature_a", "feature_b"],
            as_index=False,
        )
        .agg(
            seeds=("seed", "nunique"),
            median_delta_rho=("delta_rho_balanced", "median"),
            ci_excludes_zero_seeds=(
                "bootstrap_ci_excludes_zero", "sum"
            ),
            permutation_holm_significant_seeds=(
                "permutation_significant_holm_05", "sum"
            ),
            median_holm_p=("holm_adjusted_p_value", "median"),
            median_balanced_n=("n_balanced", "median"),
        )
    )

    summary.to_csv(
        OUTPUT_DIR / "inference_summary.csv",
        index=False,
    )

    print("\nInference summary:")
    print(summary.to_string(index=False))

    print("\nSaved:")
    print(OUTPUT_DIR / "inference_by_seed.csv")
    print(OUTPUT_DIR / "inference_summary.csv")


if __name__ == "__main__":
    main()
