from pathlib import Path

import numpy as np
import pandas as pd

from sklearn.impute import SimpleImputer
from sklearn.inspection import permutation_importance
from sklearn.model_selection import GroupShuffleSplit
from xgboost import XGBClassifier


DATA_DIR = Path.home() / "Desktop" / "CSE-CIC-IDS2018"
OUTPUT_DIR = Path("reports/behavior_relabeling_v2")
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

FILES = {
    "Infil1": DATA_DIR / "Infil1-Wednesday-28-02-2018_TrafficForML_CICFlowMeter.parquet",
    "Infil2": DATA_DIR / "Infil2-Thursday-01-03-2018_TrafficForML_CICFlowMeter.parquet",
}

SAMPLE_PER_CLASS = 20_000
N_SPLITS = 5
N_REPEATS = 5
RANDOM_STATE = 42

EXCLUDED_COLUMNS = {
    "Protocol", "Label", "target", "scenario", "role",
    "timestamp", "Timestamp", "Flow ID",
}


def load_scenario(path):
    df = pd.read_parquet(path)

    labels = df["Label"].astype(str).str.strip().str.lower()
    df = df.loc[df["Protocol"].eq(17)].copy()
    labels = labels.loc[df.index]

    df["target"] = labels.map({
        "benign": 0,
        "infilteration": 1,
        "infiltration": 1,
    })

    df = df.loc[df["target"].notna()].copy()
    df["target"] = df["target"].astype(int)

    numeric_columns = [
        col for col in df.select_dtypes(include=np.number).columns
        if col not in EXCLUDED_COLUMNS
    ]

    sampled = pd.concat(
    [
        group.sample(
            n=min(len(group), SAMPLE_PER_CLASS),
            random_state=RANDOM_STATE,
        )
        for _, group in df.groupby("target")
    ],
    ignore_index=True,
)

    X = sampled[numeric_columns].replace([np.inf, -np.inf], np.nan)
    y = sampled["target"].to_numpy()

    # Exact feature-row groups prevent identical rows crossing the split.
    groups = pd.util.hash_pandas_object(X, index=False).to_numpy()

    return X, y, groups


def main():
    all_results = []

    for scenario, path in FILES.items():
        print(f"\n{'=' * 65}")
        print(f"SCENARIO: {scenario}")
        print(f"{'=' * 65}")

        X, y, groups = load_scenario(path)
        print(f"Rows: {len(X):,}; features: {X.shape[1]}")

        splitter = GroupShuffleSplit(
            n_splits=N_SPLITS,
            test_size=0.20,
            random_state=RANDOM_STATE,
        )

        for split_number, (train_idx, val_idx) in enumerate(
            splitter.split(X, y, groups), start=1
        ):
            X_train, X_val = X.iloc[train_idx], X.iloc[val_idx]
            y_train, y_val = y[train_idx], y[val_idx]

            imputer = SimpleImputer(
                strategy="median",
                keep_empty_features=True,
            )
            X_train_imp = imputer.fit_transform(X_train)
            X_val_imp = imputer.transform(X_val)

            model = XGBClassifier(
                n_estimators=250,
                max_depth=5,
                learning_rate=0.05,
                subsample=0.8,
                colsample_bytree=0.8,
                min_child_weight=3,
                objective="binary:logistic",
                eval_metric="logloss",
                random_state=RANDOM_STATE,
                n_jobs=-1,
                tree_method="hist",
            )

            model.fit(X_train_imp, y_train)

            result = permutation_importance(
                model,
                X_val_imp,
                y_val,
                scoring="roc_auc",
                n_repeats=N_REPEATS,
                random_state=RANDOM_STATE + split_number,
                n_jobs=1,
            )

            split_results = pd.DataFrame({
                "scenario": scenario,
                "split": split_number,
                "feature": X.columns,
                "importance_mean": result.importances_mean,
                "importance_std": result.importances_std,
            })

            all_results.append(split_results)

            print(
                f"Split {split_number}/{N_SPLITS}: "
                f"train={len(train_idx):,}, validation={len(val_idx):,}"
            )

    details = pd.concat(all_results, ignore_index=True)

    details_path = OUTPUT_DIR / "infiltration_xgb_feature_importance_details.csv"
    details.to_csv(details_path, index=False)

    summary = (
        details.groupby(["scenario", "feature"])["importance_mean"]
        .agg(["mean", "std"])
        .reset_index()
        .rename(columns={
            "mean": "importance_mean",
            "std": "importance_std_across_splits",
        })
    )

    summary["rank"] = (
        summary.groupby("scenario")["importance_mean"]
        .rank(method="min", ascending=False)
        .astype(int)
    )

    summary_path = OUTPUT_DIR / "infiltration_xgb_feature_importance_summary.csv"
    summary.to_csv(summary_path, index=False)

    print("\nTOP 20 FEATURES")
    for scenario in FILES:
        print(f"\n{scenario}:")
        top = (
            summary.loc[summary["scenario"] == scenario]
            .sort_values("importance_mean", ascending=False)
            .head(20)
        )
        print(top[["feature", "importance_mean", "importance_std_across_splits", "rank"]].to_string(index=False))

    # Compare feature rankings between scenarios.
    pivot = summary.pivot(
        index="feature",
        columns="scenario",
        values="rank",
    ).dropna()

    correlation = pivot["Infil1"].corr(pivot["Infil2"], method="spearman")

    top10_infil1 = set(
        summary.loc[summary["scenario"] == "Infil1"]
        .nsmallest(10, "rank")["feature"]
    )
    top10_infil2 = set(
        summary.loc[summary["scenario"] == "Infil2"]
        .nsmallest(10, "rank")["feature"]
    )

    overlap = top10_infil1 & top10_infil2

    print("\nFEATURE RANKING COMPARISON")
    print(f"Spearman rank correlation: {correlation:.4f}")
    print(f"Top-10 overlap: {len(overlap)}/10")
    print("Shared top-10 features:", sorted(overlap))

    print("\nSaved:")
    print(details_path)
    print(summary_path)


if __name__ == "__main__":
    main()
