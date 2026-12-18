from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import pearsonr, spearmanr

PROJECT_ROOT = Path(__file__).resolve().parents[3]
INPUT_DIR = (
    PROJECT_ROOT
    / "reports"
    / "behavior_relabeling_v2"
    / "fp_cluster_analysis_overlap_ablation"
)
OUTPUT_DIR = (
    PROJECT_ROOT
    / "reports"
    / "behavior_relabeling_v2"
    / "fp_cluster_common_rows"
)

ASSIGNMENTS_FILE = INPUT_DIR / "fp_cluster_assignments.csv"
PROFILES_FILE = INPUT_DIR / "fp_cluster_profiles.csv"

BASELINE = "baseline_all_76"
ABLATION = "without_flow_iat_min"
REMOVED_FEATURE = "Flow IAT Min"
OVERLAP_POLICIES = ["overlap_kept", "overlap_removed"]

SOURCE_NAME = "Infil2"
TARGET_NAME = "Infil1"
SAMPLE_SEEDS = [42, 123, 2024, 7, 99]


def get_variant_rows(
    assignments: pd.DataFrame,
    seed: int,
    variant: str,
    overlap_policy: str,
) -> pd.DataFrame:
    result = assignments.loc[
        (assignments["source"] == SOURCE_NAME)
        & (assignments["target"] == TARGET_NAME)
        & (assignments["sample_seed"] == seed)
        & (assignments["feature_variant"] == variant)
        & (assignments["overlap_policy"] == overlap_policy)
    ].copy()

    if result["target_row_id"].duplicated().any():
        raise ValueError(
            f"Duplicate target_row_id: seed={seed}, "
            f"variant={variant}, policy={overlap_policy}"
        )

    return result


def get_usable_features(
    profiles: pd.DataFrame,
    seed: int,
    variant: str,
    overlap_policy: str,
) -> list[str]:
    selected = profiles.loc[
        (profiles["source"] == SOURCE_NAME)
        & (profiles["target"] == TARGET_NAME)
        & (profiles["sample_seed"] == seed)
        & (profiles["feature_variant"] == variant)
        & (profiles["overlap_policy"] == overlap_policy)
    ]

    return list(dict.fromkeys(selected["feature"].dropna().tolist()))




OUTPUT_FILE = OUTPUT_DIR / "flow_iat_min_correlations.csv"
SUMMARY_FILE = OUTPUT_DIR / "flow_iat_min_correlations_summary.csv"


def benjamini_hochberg(p_values: list[float]) -> list[float]:
    """Benjamini-Hochberg FDR correction."""
    p = np.asarray(p_values, dtype=float)
    n = len(p)

    if n == 0:
        return []

    order = np.argsort(p)
    ranked = p[order]

    adjusted = ranked * n / np.arange(1, n + 1)
    adjusted = np.minimum.accumulate(adjusted[::-1])[::-1]
    adjusted = np.clip(adjusted, 0.0, 1.0)

    result = np.empty(n, dtype=float)
    result[order] = adjusted

    return result.tolist()


def calculate_correlations(
    x: np.ndarray,
    y: np.ndarray,
) -> tuple[float, float, float, float]:
    """Return Pearson r, Pearson p, Spearman rho, Spearman p."""
    if len(x) < 3:
        return np.nan, np.nan, np.nan, np.nan

    if np.std(x) == 0 or np.std(y) == 0:
        return np.nan, np.nan, np.nan, np.nan

    pearson_result = pearsonr(x, y)
    spearman_result = spearmanr(x, y)

    return (
        float(pearson_result.statistic),
        float(pearson_result.pvalue),
        float(spearman_result.statistic),
        float(spearman_result.pvalue),
    )


def run_analysis() -> None:
    existing_outputs = [
        output
        for output in (OUTPUT_FILE, SUMMARY_FILE)
        if output.exists()
    ]
    if existing_outputs:
        raise FileExistsError(
            "Refusing to overwrite existing output files: "
            + ", ".join(str(output) for output in existing_outputs)
        )

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    if not ASSIGNMENTS_FILE.exists():
        raise FileNotFoundError(ASSIGNMENTS_FILE)

    if not PROFILES_FILE.exists():
        raise FileNotFoundError(PROFILES_FILE)

    assignments = pd.read_csv(ASSIGNMENTS_FILE)
    profiles = pd.read_csv(PROFILES_FILE)

    metadata_columns = {
        "source",
        "target",
        "variant",
        "sample_seed",
        "target_position",
        "target_row_id",
        "cluster",
        "feature_variant",
        "overlap_policy",
    }

    feature_columns = [
        column
        for column in assignments.columns
        if column not in metadata_columns
    ]

    if REMOVED_FEATURE not in feature_columns:
        raise ValueError(
            f"{REMOVED_FEATURE} is missing from assignment columns"
        )

    all_results = []

    for seed in SAMPLE_SEEDS:
        print(f"\n{'=' * 75}")
        print(f"SEED {seed}")
        print("=" * 75)

        for policy in OVERLAP_POLICIES:
            print(f"\nPolicy: {policy}")

            baseline = get_variant_rows(
                assignments, seed, BASELINE, policy
            )

            ablation = get_variant_rows(
                assignments, seed, ABLATION, policy
            )

            baseline_ids = set(baseline["target_row_id"])
            ablation_ids = set(ablation["target_row_id"])

            common_ids = baseline.loc[
                baseline["target_row_id"].isin(ablation_ids),
                "target_row_id",
            ].tolist()

            if len(common_ids) < 20:
                print(f"Skipping: only {len(common_ids)} common rows")
                continue

            baseline_features = get_usable_features(
                profiles, seed, BASELINE, policy
            )

            ablation_features = get_usable_features(
                profiles, seed, ABLATION, policy
            )

            common_features = [
                feature
                for feature in baseline_features
                if feature in set(ablation_features)
                and feature != REMOVED_FEATURE
            ]

            if REMOVED_FEATURE not in baseline_features:
                raise ValueError(
                    f"{REMOVED_FEATURE} is not usable: "
                    f"seed={seed}, policy={policy}"
                )

            baseline_common = (
                baseline.set_index("target_row_id").loc[common_ids]
            )

            # These are source-imputed target values stored in assignments.
            # Use raw values, without additional scaling or clipping.
            X = baseline_common[
                [REMOVED_FEATURE] + common_features
            ].to_numpy(dtype=float)

            if not np.isfinite(X).all():
                raise ValueError(
                    f"Non-finite values: seed={seed}, policy={policy}"
                )

            x = X[:, 0]
            rows = []

            for index, feature in enumerate(common_features, start=1):
                y = X[:, index]

                pearson_r, pearson_p, spearman_rho, spearman_p = (
                    calculate_correlations(x, y)
                )

                rows.append({
                    "source": SOURCE_NAME,
                    "target": TARGET_NAME,
                    "sample_seed": seed,
                    "overlap_policy": policy,
                    "n_common_rows": len(common_ids),
                    "feature": feature,
                    "pearson_r": pearson_r,
                    "pearson_p": pearson_p,
                    "spearman_rho": spearman_rho,
                    "spearman_p": spearman_p,
                })

            valid_pearson = [
                i for i, row in enumerate(rows)
                if np.isfinite(row["pearson_p"])
            ]

            valid_spearman = [
                i for i, row in enumerate(rows)
                if np.isfinite(row["spearman_p"])
            ]

            pearson_q = benjamini_hochberg([
                rows[i]["pearson_p"] for i in valid_pearson
            ])

            spearman_q = benjamini_hochberg([
                rows[i]["spearman_p"] for i in valid_spearman
            ])

            for i, q_value in zip(valid_pearson, pearson_q):
                rows[i]["pearson_q"] = q_value

            for i, q_value in zip(valid_spearman, spearman_q):
                rows[i]["spearman_q"] = q_value

            for row in rows:
                row.setdefault("pearson_q", np.nan)
                row.setdefault("spearman_q", np.nan)

            all_results.extend(rows)

            print(f"Common rows: {len(common_ids)}")
            print(f"Common features tested: {len(rows)}")

    if not all_results:
        raise RuntimeError("No correlation results were produced")

    results = pd.DataFrame(all_results)

    results.to_csv(OUTPUT_FILE, index=False, mode="x")

    summary_rows = []

    for feature, group in results.groupby("feature"):
        spearman_values = group["spearman_rho"].dropna()
        pearson_values = group["pearson_r"].dropna()

        if len(spearman_values):
            positive = (spearman_values > 0).sum()
            negative = (spearman_values < 0).sum()
            zero = (spearman_values == 0).sum()

            dominant_sign_fraction = (
                max(positive, negative, zero) / len(spearman_values)
            )
        else:
            dominant_sign_fraction = np.nan

        summary_rows.append({
            "feature": feature,
            "n_configurations": len(group),
            "spearman_median": spearman_values.median(),
            "spearman_mean": spearman_values.mean(),
            "spearman_abs_median": spearman_values.abs().median(),
            "spearman_abs_mean": spearman_values.abs().mean(),
            "spearman_dominant_sign_fraction": dominant_sign_fraction,
            "spearman_fdr_significant_runs": (
                group["spearman_q"] < 0.05
            ).sum(),
            "pearson_median": pearson_values.median(),
            "pearson_mean": pearson_values.mean(),
            "pearson_abs_median": pearson_values.abs().median(),
            "pearson_abs_mean": pearson_values.abs().mean(),
            "pearson_fdr_significant_runs": (
                group["pearson_q"] < 0.05
            ).sum(),
        })

    summary = pd.DataFrame(summary_rows).sort_values(
        ["spearman_abs_median", "spearman_dominant_sign_fraction"],
        ascending=False,
    )

    summary.to_csv(SUMMARY_FILE, index=False, mode="x")

    print("\n" + "=" * 75)
    print("CORRELATION ANALYSIS COMPLETED")
    print("=" * 75)

    print(f"Configurations: {results.groupby(['sample_seed', 'overlap_policy']).ngroups}")
    print(f"Detailed results: {OUTPUT_FILE}")
    print(f"Summary: {SUMMARY_FILE}")

    display_columns = [
        "feature",
        "spearman_median",
        "spearman_abs_median",
        "spearman_dominant_sign_fraction",
        "spearman_fdr_significant_runs",
        "pearson_median",
    ]

    print("\nTOP 20 FEATURES:")
    print(
        summary[display_columns]
        .head(20)
        .to_string(index=False)
    )


if __name__ == "__main__":
    run_analysis()
