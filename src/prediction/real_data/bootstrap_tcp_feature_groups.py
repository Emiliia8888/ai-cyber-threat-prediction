
from pathlib import Path

import numpy as np
import pandas as pd

from sklearn.impute import SimpleImputer
from sklearn.metrics import roc_auc_score, average_precision_score

from compare_infiltration_feature_engineering import (
    FILES,
    build_models,
    OUTPUT_DIR,
)

from evaluate_infiltration_tcp_transfer import load_tcp_scenario


# ============================================================
# CONFIGURATION
# ============================================================

SEEDS = [42, 123, 2024, 7, 99]
BOOTSTRAP_REPLICATES = 2000
N_JOBS = 4

DETAILS_FILE = OUTPUT_DIR / "tcp_feature_groups_bootstrap_details.csv"
SUMMARY_FILE = OUTPUT_DIR / "tcp_feature_groups_bootstrap_summary.csv"


# ============================================================
# LOAD DATA
# ============================================================

def load_scenario(name):
    X_base, _, y = load_tcp_scenario(FILES[name])

    X_base = X_base.reset_index(drop=True)
    y = np.asarray(y, dtype=int)

    if len(X_base) != len(y):
        raise ValueError(f"{name}: X/y length mismatch")

    return X_base, y


# ============================================================
# REMOVE EXACT SOURCE-TARGET OVERLAPS
# ============================================================

def remove_exact_overlaps(X_source, y_source, X_target):
    source_hashes = pd.util.hash_pandas_object(
        X_source, index=False
    ).to_numpy()

    target_hashes = pd.util.hash_pandas_object(
        X_target, index=False
    ).to_numpy()

    keep = ~np.isin(source_hashes, np.unique(target_hashes))

    removed = int((~keep).sum())

    return (
        X_source.loc[keep].reset_index(drop=True),
        y_source[keep],
        removed,
    )


# ============================================================
# FEATURE GROUP
# ============================================================

def get_feature_groups(columns):
    timing_tokens = (
        "iat",
        "active",
        "idle",
        "flow duration",
    )

    timing_features = [
        col for col in columns
        if any(token in col.lower() for token in timing_tokens)
    ]

    without_timing = [
        col for col in columns
        if col not in timing_features
    ]

    return {
        "baseline_all_features": list(columns),
        "without_timing": without_timing,
    }


# ============================================================
# TRAIN MODEL AND RETURN TARGET PROBABILITIES
# ============================================================

def fit_and_predict(X_train, y_train, X_test, seed):
    imputer = SimpleImputer(strategy="median")

    X_train_imp = imputer.fit_transform(X_train)
    X_test_imp = imputer.transform(X_test)

    model = build_models()["XGBoost"]
    model.set_params(
        random_state=seed,
        n_jobs=N_JOBS,
    )

    model.fit(X_train_imp, y_train)

    return model.predict_proba(X_test_imp)[:, 1]


# ============================================================
# STRATIFIED PAIRED BOOTSTRAP
# ============================================================

def paired_bootstrap_differences(
    y_true,
    probabilities_baseline,
    probabilities_without_timing,
    seed,
):
    rng = np.random.default_rng(seed)

    indices_benign = np.flatnonzero(y_true == 0)
    indices_attack = np.flatnonzero(y_true == 1)

    if len(indices_benign) == 0 or len(indices_attack) == 0:
        raise ValueError("Both classes are required for bootstrap")

    roc_differences = np.empty(BOOTSTRAP_REPLICATES)
    pr_differences = np.empty(BOOTSTRAP_REPLICATES)

    for b in range(BOOTSTRAP_REPLICATES):
        # Keep class counts fixed in every bootstrap sample.
        sampled_benign = rng.choice(
            indices_benign,
            size=len(indices_benign),
            replace=True,
        )

        sampled_attack = rng.choice(
            indices_attack,
            size=len(indices_attack),
            replace=True,
        )

        indices = np.concatenate([
            sampled_benign,
            sampled_attack,
        ])

        y_boot = y_true[indices]

        # The exact same sampled rows are used for both models.
        baseline_boot = probabilities_baseline[indices]
        without_timing_boot = probabilities_without_timing[indices]

        roc_baseline = roc_auc_score(
            y_boot, baseline_boot
        )
        roc_without_timing = roc_auc_score(
            y_boot, without_timing_boot
        )

        pr_baseline = average_precision_score(
            y_boot, baseline_boot
        )
        pr_without_timing = average_precision_score(
            y_boot, without_timing_boot
        )

        # Positive difference means without_timing is better.
        roc_differences[b] = roc_without_timing - roc_baseline
        pr_differences[b] = pr_without_timing - pr_baseline

    return roc_differences, pr_differences


# ============================================================
# EVALUATE ONE TRANSFER DIRECTION
# ============================================================

def evaluate_direction(
    source_name,
    target_name,
    X_source,
    y_source,
    X_target,
    y_target,
):
    print("\n" + "=" * 85)
    print(f"BOOTSTRAP: {source_name} -> {target_name}")
    print("=" * 85)

    X_source, y_source, removed = remove_exact_overlaps(
        X_source,
        y_source,
        X_target,
    )

    print(f"Exact overlaps removed: {removed}")
    print(f"Source rows remaining: {len(X_source):,}")
    print(f"Target rows: {len(X_target):,}")

    groups = get_feature_groups(X_source.columns)

    baseline_roc_diffs = []
    baseline_pr_diffs = []

    detail_rows = []

    for seed in SEEDS:
        print(f"\nTraining models, seed={seed}")

        probabilities = {}

        for group_name, features in groups.items():
            probabilities[group_name] = fit_and_predict(
                X_source[features],
                y_source,
                X_target[features],
                seed,
            )

        p_baseline = probabilities["baseline_all_features"]
        p_without_timing = probabilities["without_timing"]

        roc_baseline = roc_auc_score(y_target, p_baseline)
        roc_without_timing = roc_auc_score(
            y_target, p_without_timing
        )

        pr_baseline = average_precision_score(
            y_target, p_baseline
        )
        pr_without_timing = average_precision_score(
            y_target, p_without_timing
        )

        roc_diffs, pr_diffs = paired_bootstrap_differences(
            y_target,
            p_baseline,
            p_without_timing,
            seed=100000 + seed,
        )

        baseline_roc_diffs.append(roc_diffs)
        baseline_pr_diffs.append(pr_diffs)

        detail_rows.append({
            "source": source_name,
            "target": target_name,
            "seed": seed,
            "roc_auc_baseline": roc_baseline,
            "roc_auc_without_timing": roc_without_timing,
            "roc_auc_difference": roc_without_timing - roc_baseline,
            "pr_auc_baseline": pr_baseline,
            "pr_auc_without_timing": pr_without_timing,
            "pr_auc_difference": pr_without_timing - pr_baseline,
            "overlaps_removed": removed,
        })

        print(
            f"  ROC-AUC: {roc_baseline:.4f} -> "
            f"{roc_without_timing:.4f} "
            f"(difference {roc_without_timing - roc_baseline:+.4f})"
        )

        print(
            f"  PR-AUC:  {pr_baseline:.4f} -> "
            f"{pr_without_timing:.4f} "
            f"(difference {pr_without_timing - pr_baseline:+.4f})"
        )

    # Each row is one bootstrap replicate.
    # Average paired differences across the five model seeds.
    roc_matrix = np.vstack(baseline_roc_diffs)
    pr_matrix = np.vstack(baseline_pr_diffs)

    mean_roc_differences = roc_matrix.mean(axis=0)
    mean_pr_differences = pr_matrix.mean(axis=0)

    summary = {
        "source": source_name,
        "target": target_name,
        "seeds": len(SEEDS),
        "bootstrap_replicates": BOOTSTRAP_REPLICATES,

        "roc_auc_difference_mean": mean_roc_differences.mean(),
        "roc_auc_ci_lower": np.percentile(
            mean_roc_differences, 2.5
        ),
        "roc_auc_ci_upper": np.percentile(
            mean_roc_differences, 97.5
        ),

        "pr_auc_difference_mean": mean_pr_differences.mean(),
        "pr_auc_ci_lower": np.percentile(
            mean_pr_differences, 2.5
        ),
        "pr_auc_ci_upper": np.percentile(
            mean_pr_differences, 97.5
        ),
    }

    return detail_rows, summary


# ============================================================
# MAIN
# ============================================================

def main():
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    print("Loading TCP scenarios...")

    X1, y1 = load_scenario("Infil1")
    X2, y2 = load_scenario("Infil2")

    if list(X1.columns) != list(X2.columns):
        raise ValueError("Feature columns differ between scenarios")

    print(f"Infil1: {len(X1):,} rows")
    print(f"Infil2: {len(X2):,} rows")
    print(f"Features: {len(X1.columns)}")
    print(f"Bootstrap replicates: {BOOTSTRAP_REPLICATES}")

    all_details = []
    all_summaries = []

    for result in [
        evaluate_direction(
            "Infil1", "Infil2", X1, y1, X2, y2
        ),
        evaluate_direction(
            "Infil2", "Infil1", X2, y2, X1, y1
        ),
    ]:
        details, summary = result
        all_details.extend(details)
        all_summaries.append(summary)

    details_df = pd.DataFrame(all_details)
    summary_df = pd.DataFrame(all_summaries)

    details_df.to_csv(DETAILS_FILE, index=False)
    summary_df.to_csv(SUMMARY_FILE, index=False)

    print("\n" + "=" * 100)
    print("PAIRED BOOTSTRAP RESULTS")
    print("=" * 100)

    print(
        summary_df.to_string(
            index=False,
            float_format=lambda value: f"{value:.5f}",
        )
    )

    print("\nInterpretation:")
    print("Positive difference = without_timing performs better.")
    print("If the 95% CI excludes zero, the difference is")
    print("statistically distinguishable from zero under this")
    print("paired, stratified bootstrap of the current test sample.")

    print("\nSaved:")
    print(DETAILS_FILE)
    print(SUMMARY_FILE)


if __name__ == "__main__":
    main()
