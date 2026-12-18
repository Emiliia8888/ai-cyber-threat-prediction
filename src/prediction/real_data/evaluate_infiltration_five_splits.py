
from pathlib import Path

import numpy as np
import pandas as pd

from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import GroupShuffleSplit


DATA_DIR = Path.home() / "Desktop" / "CSE-CIC-IDS2018"
OUTPUT_DIR = Path("reports/behavior_relabeling_v2")

SAMPLE_PER_CLASS = 20_000
SEED = 42
N_SPLITS = 5
TEST_SIZE = 0.25
THRESHOLD = 0.5

FILES = {
    "Infil1": DATA_DIR / (
        "Infil1-Wednesday-28-02-2018_TrafficForML_CICFlowMeter.parquet"
    ),
    "Infil2": DATA_DIR / (
        "Infil2-Thursday-01-03-2018_TrafficForML_CICFlowMeter.parquet"
    ),
}


def load_sample(name, path):
    print(f"\nLoading {name}: {path.name}")

    df = pd.read_parquet(path)
    df = df.loc[df["Protocol"] == 17].copy()

    labels = df["Label"].astype(str).str.strip().str.lower()

    positive = labels.isin({"infilteration", "infiltration"})
    benign = labels.eq("benign")

    df = df.loc[positive | benign].copy()

    labels = df["Label"].astype(str).str.strip().str.lower()
    df["target"] = labels.isin(
        {"infilteration", "infiltration"}
    ).astype("int8")

    parts = []

    for target in (0, 1):
        group = df.loc[df["target"] == target]

        parts.append(
            group.sample(
                n=min(SAMPLE_PER_CLASS, len(group)),
                random_state=SEED,
            )
        )

    sample = pd.concat(parts, ignore_index=True)

    print(
        f"{name}: {len(sample):,} rows; "
        f"Benign={(sample.target == 0).sum():,}; "
        f"Infiltration={(sample.target == 1).sum():,}"
    )

    return sample


def get_features(samples):
    excluded = {
        "label",
        "target",
        "protocol",
        "scenario",
        "role",
        "timestamp",
    }

    common = (
        set(samples["Infil1"].columns)
        & set(samples["Infil2"].columns)
    )

    features = sorted(
        column
        for column in common
        if column.strip().lower() not in excluded
        and pd.api.types.is_numeric_dtype(
            samples["Infil1"][column]
        )
        and pd.api.types.is_numeric_dtype(
            samples["Infil2"][column]
        )
    )

    print(f"\nNumeric model features: {len(features)}")

    return features


def prepare_data(name, df, features):
    X = df[features].replace(
        [np.inf, -np.inf],
        np.nan,
    ).copy()

    y = df["target"].to_numpy()

    # Exact feature-vector groups.
    # Group IDs are based only on features, not target labels.
    groups = (
        X.groupby(
            features,
            dropna=False,
            sort=False,
        )
        .ngroup()
        .to_numpy()
    )

    print(f"\n{name}")
    print(f"Rows: {len(X):,}")
    print(f"Unique feature groups: {len(np.unique(groups)):,}")

    return X, y, groups

def calculate_metrics(y_true, probabilities):
    predictions = (
        probabilities >= THRESHOLD
    ).astype("int8")

    tn, fp, fn, tp = confusion_matrix(
        y_true,
        predictions,
        labels=[0, 1],
    ).ravel()

    return {
        "accuracy": accuracy_score(y_true, predictions),
        "f1": f1_score(
            y_true,
            predictions,
            zero_division=0,
        ),
        "roc_auc": roc_auc_score(
            y_true,
            probabilities,
        ),
        "average_precision": average_precision_score(
            y_true,
            probabilities,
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
        "false_positive_rate": (
            fp / (fp + tn) if (fp + tn) else 0.0
        ),
        "TN": int(tn),
        "FP": int(fp),
        "FN": int(fn),
        "TP": int(tp),
    }


def train_model(X_train, y_train, X_test):
    imputer = SimpleImputer(strategy="median")

    X_train_imp = imputer.fit_transform(X_train)
    X_test_imp = imputer.transform(X_test)

    model = RandomForestClassifier(
        n_estimators=150,
        max_features="sqrt",
        min_samples_leaf=2,
        class_weight="balanced_subsample",
        random_state=SEED,
        n_jobs=-1,
    )

    model.fit(X_train_imp, y_train)

    positive_class_index = np.flatnonzero(
        model.classes_ == 1
    )

    if len(positive_class_index) != 1:
        raise RuntimeError(
            "Model does not contain exactly one positive class (1)."
        )

    return model.predict_proba(X_test_imp)[
        :, positive_class_index[0]
    ]

def evaluate_scenario(name, df, features):
    X, y, groups = prepare_data(
        name,
        df,
        features,
    )

    splitter = GroupShuffleSplit(
        n_splits=N_SPLITS,
        test_size=TEST_SIZE,
        random_state=SEED,
    )

    results = []

    for split_number, (train_idx, test_idx) in enumerate(
        splitter.split(X, y, groups=groups),
        start=1,
    ):
        print(
            f"\n{name} — SPLIT {split_number}/{N_SPLITS}"
        )

        train_groups = set(groups[train_idx])
        test_groups = set(groups[test_idx])

        if train_groups.intersection(test_groups):
            raise RuntimeError(
                "Identical feature groups crossed train/test!"
            )

        train_group_labels = pd.DataFrame({
            "group": groups[train_idx],
            "target": y[train_idx],
        })

        labels_per_group = (
            train_group_labels
            .groupby("group")["target"]
            .nunique()
        )

        conflicting_train_groups = (
            labels_per_group[
                labels_per_group > 1
            ]
            .index
            .to_numpy()
        )

        train_conflict_mask = np.isin(
            groups[train_idx],
            conflicting_train_groups,
        )

        clean_train_idx = train_idx[
            ~train_conflict_mask
        ]

        X_train_a = X.iloc[train_idx]
        y_train_a = y[train_idx]

        X_train_b = X.iloc[clean_train_idx]
        y_train_b = y[clean_train_idx]

        X_test = X.iloc[test_idx]
        y_test = y[test_idx]

        if len(np.unique(y_test)) < 2:
            raise RuntimeError(
                f"{name}, split {split_number}: "
                "test set does not contain both classes."
            )

        if len(clean_train_idx) == 0:
            raise RuntimeError(
                f"{name}, split {split_number}: "
                "Model B has no training rows after conflict removal."
            )

        if len(np.unique(y_train_b)) < 2:
            raise RuntimeError(
                f"{name}, split {split_number}: "
                "Model B training data does not contain both classes."
            )

        print(
            f"Train A: {len(X_train_a):,}; "
            f"Train B: {len(X_train_b):,}; "
            f"Test: {len(X_test):,}"
        )

        print(
            f"Conflicting training groups: "
            f"{len(conflicting_train_groups):,}; "
            f"conflicting training rows: "
            f"{int(train_conflict_mask.sum()):,}"
        )

        print("Training Model A...")

        probabilities_a = train_model(
            X_train_a,
            y_train_a,
            X_test,
        )

        metrics_a = calculate_metrics(
            y_test,
            probabilities_a,
        )

        print("Training Model B...")

        probabilities_b = train_model(
            X_train_b,
            y_train_b,
            X_test,
        )

        metrics_b = calculate_metrics(
            y_test,
            probabilities_b,
        )

        for model_name, metrics, train_rows in [
            (
                "A_all_training_rows",
                metrics_a,
                len(X_train_a),
            ),
            (
                "B_clean_training_rows",
                metrics_b,
                len(X_train_b),
            ),
        ]:
            metrics.update({
                "scenario": name,
                "split": split_number,
                "model": model_name,
                "train_rows": train_rows,
                "test_rows": len(X_test),
                "test_benign": int((y_test == 0).sum()),
                "test_infiltration": int((y_test == 1).sum()),
                "conflicting_train_groups": len(
                    conflicting_train_groups
                ),
                "conflicting_train_rows": int(
                    train_conflict_mask.sum()
                ),
            })

            results.append(metrics)

        print(
            f"ROC-AUC A: {metrics_a['roc_auc']:.4f} | "
            f"ROC-AUC B: {metrics_b['roc_auc']:.4f}"
        )

    return results

def main():
    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    samples = {
        name: load_sample(name, path)
        for name, path in FILES.items()
    }

    features = get_features(samples)

    all_results = []

    for name, df in samples.items():
        all_results.extend(
            evaluate_scenario(
                name,
                df,
                features,
            )
        )

    results_df = pd.DataFrame(all_results)

    metrics = [
        "accuracy",
        "f1",
        "roc_auc",
        "average_precision",
        "precision",
        "recall",
        "false_positive_rate",
    ]

    summary = (
        results_df
        .groupby(["scenario", "model"])[metrics]
        .agg(["mean", "std"])
        .round(4)
    )

    print("\nSUMMARY")
    print(summary)

    results_df.to_csv(
        OUTPUT_DIR / "infiltration_five_splits_details.csv",
        index=False,
    )

    summary.to_csv(
        OUTPUT_DIR / "infiltration_five_splits_summary.csv",
    )


if __name__ == "__main__":
    main()
