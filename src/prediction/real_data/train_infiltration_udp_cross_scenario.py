from pathlib import Path

import numpy as np
import pandas as pd

from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    confusion_matrix,
    precision_score,
    recall_score,
    roc_auc_score,
)


SEED = 42
SAMPLE_PER_CLASS = 20_000

DATA_DIR = Path.home() / "Desktop" / "CSE-CIC-IDS2018"
OUTPUT_DIR = Path("reports/behavior_relabeling_v2")
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

FILES = {
    "Infil1": DATA_DIR / (
        "Infil1-Wednesday-28-02-2018_TrafficForML_CICFlowMeter.parquet"
    ),
    "Infil2": DATA_DIR / (
        "Infil2-Thursday-01-03-2018_TrafficForML_CICFlowMeter.parquet"
    ),
}


def load_scenario(name: str, path: Path) -> pd.DataFrame:
    print(f"\nLoading {name}: {path.name}")

    if not path.exists():
        raise FileNotFoundError(f"Dataset not found: {path}")

    df = pd.read_parquet(path)

    if "Protocol" not in df.columns or "Label" not in df.columns:
        raise ValueError(
            f"{name}: expected Protocol and Label columns. "
            f"Found: {df.columns.tolist()}"
        )

    # Keep UDP only.
    df = df.loc[df["Protocol"] == 17].copy()

    labels = (
        df["Label"]
        .astype(str)
        .str.strip()
        .str.lower()
    )

    # CIC-IDS2018 may use the spelling "Infilteration".
    positive_labels = {"infilteration", "infiltration"}
    df = df.loc[
        labels.eq("benign") | labels.isin(positive_labels)
    ].copy()

    labels = (
        df["Label"]
        .astype(str)
        .str.strip()
        .str.lower()
    )
    df["target"] = labels.isin(positive_labels).astype("int8")

    print(f"{name} UDP rows: {len(df):,}")
    print("Class counts:")
    print(df["target"].map({0: "Benign", 1: "Infiltration"}).value_counts())

    if df["target"].nunique() != 2:
        raise ValueError(
            f"{name}: both Benign and Infiltration UDP records are required."
        )

    return df


def make_sample(df: pd.DataFrame, scenario: str) -> pd.DataFrame:
    parts = []

    for target_value in (0, 1):
        group = df.loc[df["target"] == target_value]

        n = min(SAMPLE_PER_CLASS, len(group))
        if n == 0:
            raise ValueError(
                f"{scenario}: class {target_value} has no records."
            )

        parts.append(
            group.sample(n=n, random_state=SEED)
        )

    sample = pd.concat(parts, ignore_index=True)
    sample = sample.sample(frac=1, random_state=SEED).reset_index(drop=True)

    print(
        f"{scenario} sample: {len(sample):,} rows "
        f"({(sample['target'] == 0).sum():,} Benign, "
        f"{(sample['target'] == 1).sum():,} Infiltration)"
    )
    return sample


def get_feature_columns(df1: pd.DataFrame, df2: pd.DataFrame) -> list[str]:
    excluded = {
        "label",
        "target",
        "protocol",
        "scenario",
        "role",
        "timestamp",
    }

    common = set(df1.columns).intersection(df2.columns)

    features = []
    for column in sorted(common):
        if column.strip().lower() in excluded:
            continue

        if (
            pd.api.types.is_numeric_dtype(df1[column])
            and pd.api.types.is_numeric_dtype(df2[column])
        ):
            features.append(column)

    if not features:
        raise ValueError("No common numeric feature columns found.")

    return features


def remove_exact_train_test_duplicates(
    X_train: pd.DataFrame,
    X_test: pd.DataFrame,
    y_train: pd.Series,
) -> tuple[pd.DataFrame, pd.Series, int]:
    """
    Remove training rows whose exact raw feature rows also occur in test.
    No rounding or approximate fingerprints are used.
    """
    train_hashes = pd.util.hash_pandas_object(
        X_train, index=False
    )
    test_hashes = pd.util.hash_pandas_object(
        X_test, index=False
    )

    overlapping_hashes = set(test_hashes.tolist())
    keep = ~train_hashes.isin(overlapping_hashes)

    removed = int((~keep).sum())

    return (
        X_train.loc[keep].reset_index(drop=True),
        y_train.loc[keep].reset_index(drop=True),
        removed,
    )


def run_direction(
    train_name: str,
    test_name: str,
    train_df: pd.DataFrame,
    test_df: pd.DataFrame,
    features: list[str],
) -> dict:
    print(f"\n{'=' * 65}")
    print(f"TRAIN: {train_name}  |  TEST: {test_name}")
    print(f"{'=' * 65}")

    train = make_sample(train_df, train_name)
    test = make_sample(test_df, test_name)

    X_train = (
        train[features]
        .replace([np.inf, -np.inf], np.nan)
        .reset_index(drop=True)
    )
    X_test = (
        test[features]
        .replace([np.inf, -np.inf], np.nan)
        .reset_index(drop=True)
    )

    y_train = train["target"].reset_index(drop=True)
    y_test = test["target"].reset_index(drop=True)

    X_train, y_train, removed = remove_exact_train_test_duplicates(
        X_train, X_test, y_train
    )

    print(f"Features: {len(features)}")
    print(f"Exact train/test duplicate rows removed from train: {removed:,}")
    print(f"Final train rows: {len(X_train):,}")
    print(f"Test rows: {len(X_test):,}")

    if y_train.nunique() != 2:
        raise ValueError(
            "Only one class remains in training after duplicate removal."
        )

    # Fit imputation on training data only.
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

    print("Training Random Forest...")
    model.fit(X_train_imp, y_train)

    probabilities = model.predict_proba(X_test_imp)[:, 1]
    predictions = (probabilities >= 0.5).astype("int8")

    tn, fp, fn, tp = confusion_matrix(
        y_test, predictions, labels=[0, 1]
    ).ravel()

    metrics = {
        "train_scenario": train_name,
        "test_scenario": test_name,
        "train_rows": len(X_train),
        "test_rows": len(X_test),
        "features": len(features),
        "exact_duplicates_removed": removed,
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
        "mean_benign_score": float(
            probabilities[y_test.to_numpy() == 0].mean()
        ),
        "mean_infiltration_score": float(
            probabilities[y_test.to_numpy() == 1].mean()
        ),
    }

    print("\nRESULTS")
    for key, value in metrics.items():
        if isinstance(value, float):
            print(f"{key:30s}: {value:.6f}")
        else:
            print(f"{key:30s}: {value}")

    predictions_df = pd.DataFrame({
        "train_scenario": train_name,
        "test_scenario": test_name,
        "target": y_test,
        "prediction": predictions,
        "attack_probability": probabilities,
    })

    output_name = f"infiltration_udp_{train_name}_to_{test_name}"
    predictions_path = OUTPUT_DIR / f"{output_name}_predictions.csv"
    predictions_df.to_csv(predictions_path, index=False)
    print(f"\nPredictions saved: {predictions_path}")

    return metrics


def main():
    infil1 = load_scenario("Infil1", FILES["Infil1"])
    infil2 = load_scenario("Infil2", FILES["Infil2"])

    features = get_feature_columns(infil1, infil2)

    print(f"\nCommon numeric features (excluding Protocol): {len(features)}")
    print(features)

    results = []

    results.append(
        run_direction(
            "Infil1", "Infil2", infil1, infil2, features
        )
    )

    results.append(
        run_direction(
            "Infil2", "Infil1", infil2, infil1, features
        )
    )

    summary = pd.DataFrame(results)
    summary_path = OUTPUT_DIR / "infiltration_udp_cross_scenario_summary.csv"
    summary.to_csv(summary_path, index=False)

    print("\n" + "=" * 65)
    print("CROSS-SCENARIO SUMMARY")
    print("=" * 65)
    print(summary.to_string(index=False))
    print(f"\nSummary saved: {summary_path}")


if __name__ == "__main__":
    main()
