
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


def prepare_groups(df, features):
    X = df[features].replace(
        [np.inf, -np.inf],
        np.nan,
    ).copy()

    y = df["target"].to_numpy()

    # Exact feature-vector groups.
    groups = (
        X.groupby(
            features,
            dropna=False,
            sort=False,
        )
        .ngroup()
        .to_numpy()
    )

    group_labels = pd.DataFrame(
        {
            "group": groups,
            "target": y,
        }
    )

    labels_per_group = (
        group_labels.groupby("group")["target"].nunique()
    )

    conflicting_groups = set(
        labels_per_group[
            labels_per_group > 1
        ].index
    )

    conflict_mask = np.isin(
        groups,
        list(conflicting_groups),
    )

    print(f"Unique feature groups: {len(labels_per_group):,}")
    print(f"Conflicting groups:    {len(conflicting_groups):,}")
    print(f"Rows in conflicts:     {int(conflict_mask.sum()):,}")

    return X, y, groups, conflict_mask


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


def train_and_evaluate(
    model_name,
    X_train,
    y_train,
    X_test,
    y_test,
):
    print(f"\nTraining {model_name}...")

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

    probabilities = model.predict_proba(X_test_imp)[:, 1]

    metrics = calculate_metrics(
        y_test,
        probabilities,
    )

    metrics["model"] = model_name
    metrics["train_rows"] = len(X_train)
    metrics["test_rows"] = len(X_test)

    return metrics, probabilities


def run_scenario(name, df, features):
    print("\n" + "=" * 75)
    print(f"SCENARIO: {name}")
    print("=" * 75)

    X, y, groups, conflict_mask = prepare_groups(
        df,
        features,
    )

    # One fixed group-based split for both models.
    splitter = GroupShuffleSplit(
        n_splits=1,
        test_size=TEST_SIZE,
        random_state=SEED,
    )

    train_idx, test_idx = next(
        splitter.split(X, y, groups=groups)
    )

    train_groups = set(groups[train_idx])
    test_groups = set(groups[test_idx])

    if train_groups.intersection(test_groups):
        raise RuntimeError(
            "Identical feature groups crossed train/test!"
        )

    # Test set: clean rows only.
    clean_test_mask = ~conflict_mask[test_idx]
    clean_test_idx = test_idx[clean_test_mask]

    X_test = X.iloc[clean_test_idx]
    y_test = y[clean_test_idx]

    # Model A: all training rows, including conflicts.
    X_train_all = X.iloc[train_idx]
    y_train_all = y[train_idx]

    # Model B: only non-conflicting training rows.
    clean_train_mask = ~conflict_mask[train_idx]
    clean_train_idx = train_idx[clean_train_mask]

    X_train_clean = X.iloc[clean_train_idx]
    y_train_clean = y[clean_train_idx]

    print("\nCOMMON TEST SET")
    print(f"Test rows:        {len(clean_test_idx):,}")
    print(f"Test Benign:      {(y_test == 0).sum():,}")
    print(f"Test Infiltration:{(y_test == 1).sum():,}")
    print(f"Test conflicts:   {int(conflict_mask[clean_test_idx].sum()):,}")

    print("\nTRAINING SETS")
    print(f"Model A rows: {len(X_train_all):,}")
    print(f"Model B rows: {len(X_train_clean):,}")
    print(
        f"Conflicting rows removed from Model B: "
        f"{len(X_train_all) - len(X_train_clean):,}"
    )

    # Model A.
    metrics_a, probabilities_a = train_and_evaluate(
        "A_all_training_rows",
        X_train_all,
        y_train_all,
        X_test,
        y_test,
    )

    # Model B.
    metrics_b, probabilities_b = train_and_evaluate(
        "B_clean_training_rows",
        X_train_clean,
        y_train_clean,
        X_test,
        y_test,
    )

    # Verify that both models were evaluated on identical targets.
    if len(probabilities_a) != len(probabilities_b):
        raise RuntimeError("Test set sizes differ!")

    metrics_a["scenario"] = name
    metrics_b["scenario"] = name

    results = [metrics_a, metrics_b]

    # Paired prediction output.
    predictions = pd.DataFrame(
        {
            "scenario": name,
            "y_true": y_test,
            "probability_model_A": probabilities_a,
            "probability_model_B": probabilities_b,
            "prediction_model_A": (
                probabilities_a >= THRESHOLD
            ).astype("int8"),
            "prediction_model_B": (
                probabilities_b >= THRESHOLD
            ).astype("int8"),
        }
    )

    return results, predictions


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
    all_predictions = []

    for name, df in samples.items():
        results, predictions = run_scenario(
            name,
            df,
            features,
        )

        all_results.extend(results)
        all_predictions.append(predictions)

    summary = pd.DataFrame(all_results)

    predictions_df = pd.concat(
        all_predictions,
        ignore_index=True,
    )

    summary_path = (
        OUTPUT_DIR
        / "infiltration_conflict_controlled_comparison.csv"
    )

    predictions_path = (
        OUTPUT_DIR
        / "infiltration_conflict_controlled_predictions.csv"
    )

    summary.to_csv(
        summary_path,
        index=False,
    )

    predictions_df.to_csv(
        predictions_path,
        index=False,
    )

    print("\n" + "=" * 85)
    print("CONTROLLED COMPARISON")
    print("=" * 85)

    columns = [
        "scenario",
        "model",
        "train_rows",
        "test_rows",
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
