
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

    # UDP only.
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

        sample_size = min(SAMPLE_PER_CLASS, len(group))

        parts.append(
            group.sample(
                n=sample_size,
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


def prepare_features(samples):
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
    """
    Prepare feature matrix, target labels, and exact feature groups.

    Group IDs depend only on feature values, never on target labels.
    No rows are removed at this stage.
    """

    X = df[features].replace(
        [np.inf, -np.inf],
        np.nan,
    ).copy()

    y = df["target"].to_numpy()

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

def evaluate_model(name, X, y, groups):
    """
    Split by exact feature groups.

    Detect and remove conflicting groups only from training data.
    Keep the complete test partition unchanged.
    """

    splitter = GroupShuffleSplit(
        n_splits=1,
        test_size=TEST_SIZE,
        random_state=SEED,
    )

    train_idx, test_idx = next(
        splitter.split(X, y, groups=groups)
    )

    X_train = X.iloc[train_idx]
    X_test = X.iloc[test_idx]

    y_train = y[train_idx]
    y_test = y[test_idx]

    groups_train = groups[train_idx]
    groups_test = groups[test_idx]

    overlap = set(groups_train).intersection(set(groups_test))

    if overlap:
        raise RuntimeError(
            f"{name}: identical feature groups crossed train/test!"
        )

    train_group_labels = pd.DataFrame({
        "group": groups_train,
        "target": y_train,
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
        groups_train,
        conflicting_train_groups,
    )

    clean_train_idx = train_idx[
        ~train_conflict_mask
    ]

    X_train_clean = X.iloc[clean_train_idx]
    y_train_clean = y[clean_train_idx]

    if len(np.unique(y_test)) < 2:
        raise RuntimeError(
            f"{name}: test set does not contain both classes."
        )

    if len(clean_train_idx) == 0:
        raise RuntimeError(
            f"{name}: no training rows remain after conflict removal."
        )

    if len(np.unique(y_train_clean)) < 2:
        raise RuntimeError(
            f"{name}: clean training data does not contain both classes."
        )

    conflicting_vectors = len(conflicting_train_groups)
    conflicting_rows = int(train_conflict_mask.sum())

    print(f"\n{name} TRAIN/TEST")
    print(f"Original train rows: {len(train_idx):,}")
    print(f"Clean train rows:    {len(clean_train_idx):,}")
    print(f"Test rows:           {len(test_idx):,}")
    print(f"Conflicting groups:  {conflicting_vectors:,}")
    print(f"Conflicting rows:    {conflicting_rows:,}")
    print(f"Overlapping groups:  {len(overlap)}")

    print(
        f"Train Benign:       {(y_train_clean == 0).sum():,}"
    )
    print(
        f"Train Infiltration: {(y_train_clean == 1).sum():,}"
    )
    print(f"Test Benign:        {(y_test == 0).sum():,}")
    print(f"Test Infiltration:  {(y_test == 1).sum():,}")

    imputer = SimpleImputer(strategy="median")

    X_train_imp = imputer.fit_transform(X_train_clean)
    X_test_imp = imputer.transform(X_test)

    model = RandomForestClassifier(
        n_estimators=150,
        max_features="sqrt",
        min_samples_leaf=2,
        class_weight="balanced_subsample",
        random_state=SEED,
        n_jobs=-1,
    )

    print(f"\nTraining Random Forest for {name}...")

    model.fit(X_train_imp, y_train_clean)

    positive_class_index = np.flatnonzero(
        model.classes_ == 1
    )

    if len(positive_class_index) != 1:
        raise RuntimeError(
            "Model does not contain exactly one positive class (1)."
        )

    probabilities = model.predict_proba(X_test_imp)[
        :, positive_class_index[0]
    ]

    predictions = (
        probabilities >= THRESHOLD
    ).astype("int8")

    tn, fp, fn, tp = confusion_matrix(
        y_test,
        predictions,
        labels=[0, 1],
    ).ravel()

    metrics = {
        "scenario": name,
        "train_rows_before_removal": len(train_idx),
        "train_rows": len(clean_train_idx),
        "test_rows": len(test_idx),
        "conflicting_train_groups": conflicting_vectors,
        "conflicting_train_rows": conflicting_rows,
        "accuracy": accuracy_score(y_test, predictions),
        "f1": f1_score(y_test, predictions, zero_division=0),
        "roc_auc": roc_auc_score(y_test, probabilities),
        "average_precision": average_precision_score(
            y_test,
            probabilities,
        ),
        "precision": precision_score(
            y_test,
            predictions,
            zero_division=0,
        ),
        "recall": recall_score(
            y_test,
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
        "mean_benign_score": float(
            probabilities[y_test == 0].mean()
        ),
        "mean_infiltration_score": float(
            probabilities[y_test == 1].mean()
        ),
    }

    print(f"\n{name} RESULTS")

    for key, value in metrics.items():
        if isinstance(value, str):
            print(f"{key:30s}: {value}")
        elif isinstance(value, float):
            print(f"{key:30s}: {value:.6f}")
        else:
            print(f"{key:30s}: {value:,}")

    predictions_df = pd.DataFrame(
        {
            "scenario": name,
            "y_true": y_test,
            "probability": probabilities,
            "prediction": predictions,
        }
    )

    return metrics, predictions_df

def main():
    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    samples = {
        name: load_sample(name, path)
        for name, path in FILES.items()
    }

    features = prepare_features(samples)

    all_metrics = []
    all_predictions = []

    for name, df in samples.items():
        X, y, groups = prepare_data(
            name,
            df,
            features,
        )

        metrics, predictions = evaluate_model(
            name,
            X,
            y,
            groups,
        )

        all_metrics.append(metrics)
        all_predictions.append(predictions)

    summary = pd.DataFrame(all_metrics)

    summary_path = (
        OUTPUT_DIR
        / "infiltration_without_conflicts_summary.csv"
    )

    predictions_path = (
        OUTPUT_DIR
        / "infiltration_without_conflicts_predictions.csv"
    )

    summary.to_csv(
        summary_path,
        index=False,
    )

    pd.concat(
        all_predictions,
        ignore_index=True,
    ).to_csv(
        predictions_path,
        index=False,
    )

    print("\n" + "=" * 75)
    print("FINAL SUMMARY: WITHOUT CONFLICTING FEATURE VECTORS")
    print("=" * 75)

    columns = [
        "scenario",
        "train_rows_before_removal",
        "train_rows",
        "test_rows",
        "conflicting_train_groups",
        "conflicting_train_rows",
        "accuracy",
        "f1",
        "roc_auc",
        "average_precision",
        "precision",
        "recall",
        "false_positive_rate",
    ]

    print(
        summary[columns].to_string(
            index=False,
            float_format=lambda value: f"{value:.6f}",
        )
    )

    print(f"\nSaved summary: {summary_path}")
    print(f"Saved predictions: {predictions_path}")

if __name__ == "__main__":
    main()
