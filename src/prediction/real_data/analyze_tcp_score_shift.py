
from pathlib import Path
import sys

import numpy as np
import pandas as pd

from scipy.stats import ks_2samp
from sklearn.impute import SimpleImputer
from sklearn.model_selection import GroupShuffleSplit

SCRIPT_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(SCRIPT_DIR))

from evaluate_infiltration_tcp_transfer import (
    FILES,
    load_tcp_scenario,
)
from compare_infiltration_feature_engineering import (
    build_models,
    OUTPUT_DIR,
)

SEEDS = [42, 123, 2024, 7, 99]
VALIDATION_SIZE = 0.25

CLASS_NAMES = {
    0: "Benign",
    1: "Infiltration",
}


def summarize_scores(scores):
    return {
        "count": len(scores),
        "mean": np.mean(scores),
        "std": np.std(scores, ddof=1),
        "median": np.median(scores),
        "q90": np.quantile(scores, 0.90),
        "q95": np.quantile(scores, 0.95),
        "q99": np.quantile(scores, 0.99),
    }


def evaluate_direction(source_name, target_name):
    print("\n" + "=" * 85)
    print(f"SCORE DISTRIBUTION: {source_name} -> {target_name}")
    print("=" * 85)

    X_source, _, y_source = load_tcp_scenario(FILES[source_name])
    X_target, _, y_target = load_tcp_scenario(FILES[target_name])

    # Remove exact source-target feature-vector overlaps.
    target_hashes = set(
        pd.util.hash_pandas_object(
            X_target, index=False
        ).to_numpy()
    )

    source_hashes = pd.util.hash_pandas_object(
        X_source, index=False
    )

    overlap_mask = source_hashes.isin(target_hashes).to_numpy()
    keep = ~overlap_mask

    X_source = X_source.iloc[keep].reset_index(drop=True)
    y_source = y_source[keep]

    print(f"Exact overlaps removed: {overlap_mask.sum():,}")

    groups = pd.util.hash_pandas_object(
        X_source, index=False
    ).to_numpy()

    rows = []

    for seed in SEEDS:
        print(f"\nSeed {seed}")

        splitter = GroupShuffleSplit(
            n_splits=1,
            test_size=VALIDATION_SIZE,
            random_state=seed,
        )

        train_idx, val_idx = next(
            splitter.split(X_source, y_source, groups=groups)
        )

        X_train = X_source.iloc[train_idx]
        X_val = X_source.iloc[val_idx]

        y_train = y_source[train_idx]
        y_val = y_source[val_idx]

        imputer = SimpleImputer(
            strategy="median",
            keep_empty_features=True,
        )

        X_train_imp = imputer.fit_transform(X_train)
        X_val_imp = imputer.transform(X_val)
        X_target_imp = imputer.transform(X_target)

        model = build_models()["XGBoost"]
        model.fit(X_train_imp, y_train)

        val_scores = model.predict_proba(X_val_imp)[:, 1]
        target_scores = model.predict_proba(X_target_imp)[:, 1]

        for class_id, class_name in CLASS_NAMES.items():
            val_class_scores = val_scores[y_val == class_id]
            target_class_scores = target_scores[y_target == class_id]

            val_stats = summarize_scores(val_class_scores)
            target_stats = summarize_scores(target_class_scores)

            ks_result = ks_2samp(
                val_class_scores,
                target_class_scores,
            )

            for domain, stats in [
                ("Source_Validation", val_stats),
                ("Target_Test", target_stats),
            ]:
                rows.append({
                    "source": source_name,
                    "target": target_name,
                    "seed": seed,
                    "class": class_name,
                    "domain": domain,
                    **stats,
                })

            print(
                f"{class_name:12s} | "
                f"Validation median={val_stats['median']:.4f} | "
                f"Target median={target_stats['median']:.4f} | "
                f"KS={ks_result.statistic:.4f} | "
                f"KS p-value={ks_result.pvalue:.3e}"
            )

    return rows


def main():
    all_rows = []

    all_rows.extend(
        evaluate_direction("Infil1", "Infil2")
    )

    all_rows.extend(
        evaluate_direction("Infil2", "Infil1")
    )

    details = pd.DataFrame(all_rows)

    details_path = OUTPUT_DIR / "tcp_score_shift_details.csv"
    details.to_csv(details_path, index=False)

    metric_columns = [
        "mean",
        "std",
        "median",
        "q90",
        "q95",
        "q99",
    ]

    summary = (
        details
        .groupby(
            ["source", "target", "class", "domain"]
        )[metric_columns]
        .agg(["mean", "std"])
        .reset_index()
    )

    summary_path = OUTPUT_DIR / "tcp_score_shift_summary.csv"
    summary.to_csv(summary_path, index=False)

    print("\n" + "=" * 100)
    print("SCORE DISTRIBUTION SUMMARY: MEAN ± STD ACROSS SEEDS")
    print("=" * 100)

    for _, row in summary.iterrows():
        print(
            f"\n{row[('source', '')]} -> {row[('target', '')]} | "
            f"{row[('class', '')]} | {row[('domain', '')]}"
        )

        for metric in metric_columns:
            mean = row[(metric, "mean")]
            std = row[(metric, "std")]
            print(f"  {metric:10s}: {mean:.4f} ± {std:.4f}")

    print("\nSaved details:", details_path)
    print("Saved summary:", summary_path)


if __name__ == "__main__":
    main()
