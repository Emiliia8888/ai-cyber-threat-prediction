from pathlib import Path

import numpy as np
import pandas as pd

from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.model_selection import GroupShuffleSplit
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    confusion_matrix,
    precision_score,
    recall_score,
    roc_auc_score,
)

DATA_DIR = Path.home() / "Desktop" / "CSE-CIC-IDS2018"
OUTPUT_DIR = Path("reports/behavior_relabeling_v2")
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

SEED = 42
SAMPLE_PER_CLASS = 20_000

FILES = {
    "Infil1": DATA_DIR / (
        "Infil1-Wednesday-28-02-2018_TrafficForML_CICFlowMeter.parquet"
    ),
    "Infil2": DATA_DIR / (
        "Infil2-Thursday-01-03-2018_TrafficForML_CICFlowMeter.parquet"
    ),
}


def load_sample(name, path):
    df = pd.read_parquet(path)
    df = df.loc[df["Protocol"] == 17].copy()

    labels = df["Label"].astype(str).str.strip().str.lower()
    positive = labels.isin({"infilteration", "infiltration"})
    benign = labels.eq("benign")

    df = df.loc[positive | benign].copy()
    labels = df["Label"].astype(str).str.strip().str.lower()
    df["target"] = labels.isin({"infilteration", "infiltration"}).astype("int8")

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


def evaluate(name, df, features):
    X = df[features].replace([np.inf, -np.inf], np.nan)
    y = df["target"].reset_index(drop=True)

    # Group identical raw feature vectors so they cannot cross the split.
    groups = pd.util.hash_pandas_object(
        X, index=False
    ).to_numpy()

    splitter = GroupShuffleSplit(
        n_splits=1,
        test_size=0.25,
        random_state=SEED,
    )

    train_idx, test_idx = next(
        splitter.split(X, y, groups=groups)
    )

    X_train = X.iloc[train_idx]
    X_test = X.iloc[test_idx]
    y_train = y.iloc[train_idx]
    y_test = y.iloc[test_idx]

    print(f"\n{'=' * 60}")
    print(f"{name}: WITHIN-SCENARIO EVALUATION")
    print(f"{'=' * 60}")
    print(f"Train rows: {len(train_idx):,}")
    print(f"Test rows: {len(test_idx):,}")
    print(f"Train classes: {y_train.value_counts().to_dict()}")
    print(f"Test classes: {y_test.value_counts().to_dict()}")

    if y_train.nunique() != 2 or y_test.nunique() != 2:
        raise ValueError(
            f"{name}: split does not contain both classes. "
            "Cannot calculate ROC-AUC."
        )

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
    predictions = (probabilities >= 0.5).astype("int8")

    tn, fp, fn, tp = confusion_matrix(
        y_test, predictions, labels=[0, 1]
    ).ravel()

    result = {
        "scenario": name,
        "train_rows": len(train_idx),
        "test_rows": len(test_idx),
        "train_benign": int((y_train == 0).sum()),
        "train_infiltration": int((y_train == 1).sum()),
        "test_benign": int((y_test == 0).sum()),
        "test_infiltration": int((y_test == 1).sum()),
        "features": len(features),
        "accuracy": accuracy_score(y_test, predictions),
        "roc_auc": roc_auc_score(y_test, probabilities),
        "pr_auc": average_precision_score(y_test, probabilities),
        "precision": precision_score(
            y_test, predictions, zero_division=0
        ),
        "recall": recall_score(
            y_test, predictions, zero_division=0
        ),
        "fpr": fp / (fp + tn) if (fp + tn) else 0.0,
        "tn": int(tn),
        "fp": int(fp),
        "fn": int(fn),
        "tp": int(tp),
    }

    print("\nMETRICS")
    for key, value in result.items():
        if isinstance(value, float):
            print(f"{key:25s}: {value:.6f}")
        else:
            print(f"{key:25s}: {value}")

    pred_df = pd.DataFrame({
        "scenario": name,
        "target": y_test.to_numpy(),
        "prediction": predictions,
        "attack_probability": probabilities,
    })

    output_path = OUTPUT_DIR / (
        f"infiltration_udp_{name}_within_predictions.csv"
    )
    pred_df.to_csv(output_path, index=False)
    print(f"Predictions saved: {output_path}")

    return result


def main():
    samples = {
        name: load_sample(name, path)
        for name, path in FILES.items()
    }

    excluded = {
        "label", "target", "protocol", "scenario", "role", "timestamp"
    }

    common = set(samples["Infil1"].columns) & set(samples["Infil2"].columns)
    features = sorted(
        c for c in common
        if c.strip().lower() not in excluded
        and pd.api.types.is_numeric_dtype(samples["Infil1"][c])
        and pd.api.types.is_numeric_dtype(samples["Infil2"][c])
    )

    print(f"\nFeatures: {len(features)}")

    results = [
        evaluate(name, df, features)
        for name, df in samples.items()
    ]

    summary = pd.DataFrame(results)
    output_path = OUTPUT_DIR / "infiltration_udp_within_scenario_summary.csv"
    summary.to_csv(output_path, index=False)

    print("\n" + "=" * 65)
    print("WITHIN-SCENARIO SUMMARY")
    print("=" * 65)
    print(summary.to_string(index=False))
    print(f"\nSummary saved: {output_path}")


if __name__ == "__main__":
    main()
