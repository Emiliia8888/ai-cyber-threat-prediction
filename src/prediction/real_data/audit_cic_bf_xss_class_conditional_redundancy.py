
from pathlib import Path
from itertools import combinations
import gc

import pandas as pd

from src.prediction.real_data.cic_clean_scenario_split import load_files
from src.prediction.real_data.cic_feature_engineering import add_cic_features
from src.prediction.real_data.cic_preprocessing import clean_invalid_values


FILES = [
    "Benign-Monday-no-metadata.parquet",
    "Bruteforce-Tuesday-no-metadata.parquet",
    "DoS-Wednesday-no-metadata.parquet",
    "Infiltration-Thursday-no-metadata.parquet",
    "WebAttacks-Thursday-no-metadata.parquet",
    "Botnet-Friday-no-metadata.parquet",
    "DDoS-Friday-no-metadata.parquet",
    "Portscan-Friday-no-metadata.parquet",
]

BF = "Web Attack Brute Force"
XSS = "Web Attack XSS"

MIN_CLASS_COUNT = 100
RANDOM_STATE = 42
OUTPUT_DIR = Path(
    "reports/cic_bf_xss_class_conditional_redundancy"
)


def normalize_labels(df):
    result = df.copy()
    result["Label"] = (
        result["Label"]
        .astype(str)
        .str.replace("\uFFFD", " ", regex=False)
        .str.replace(r"\s+", " ", regex=True)
        .str.strip()
    )
    return result


def columns_are_equal(a, b):
    equal_values = a.eq(b).fillna(False)
    both_missing = a.isna() & b.isna()
    return bool((equal_values | both_missing).all())


def analyze_class(X, label):
    cardinality_rows = []

    for feature in X.columns:
        series = X[feature]
        unique_count = int(series.nunique(dropna=False))

        cardinality_rows.append({
            "class": label,
            "feature": feature,
            "dtype": str(series.dtype),
            "unique_values": unique_count,
            "missing_count": int(series.isna().sum()),
            "is_constant": unique_count <= 1,
        })

    cardinality = pd.DataFrame(cardinality_rows)

    constant_features = cardinality.loc[
        cardinality["is_constant"], "feature"
    ].tolist()

    nonconstant_features = cardinality.loc[
        ~cardinality["is_constant"], "feature"
    ].tolist()

    duplicate_rows = []

    for feature_a, feature_b in combinations(
        nonconstant_features, 2
    ):
        if columns_are_equal(X[feature_a], X[feature_b]):
            duplicate_rows.append({
                "class": label,
                "feature_a": feature_a,
                "feature_b": feature_b,
                "unique_values": int(
                    X[feature_a].nunique(dropna=False)
                ),
            })

    duplicates = pd.DataFrame(
        duplicate_rows,
        columns=[
            "class",
            "feature_a",
            "feature_b",
            "unique_values",
        ],
    )

    return cardinality, constant_features, duplicates


def main():
    print("=" * 70)
    print("BF/XSS CLASS-CONDITIONAL REDUNDANCY AUDIT")
    print("=" * 70)

    print("\n[1] Loading data...")
    df = load_files(FILES)

    print("Initial rows:", len(df))

    df = normalize_labels(df)

    before = len(df)
    df = df.drop_duplicates().copy()
    print("Duplicate rows removed:", before - len(df))

    counts = df["Label"].value_counts()
    rare_classes = counts[counts < MIN_CLASS_COUNT].index.tolist()

    df = df[~df["Label"].isin(rare_classes)].copy()

    print("Rows after rare-class filtering:", len(df))

    print("\n[2] Feature engineering...")
    df = clean_invalid_values(df)
    df = add_cic_features(df)

    X = df.drop(columns=["Label"])
    y = df["Label"]

    print("\n[3] Reproducing train/test split...")
    X_train, _, y_train, _ = __import__(
        "sklearn.model_selection",
        fromlist=["train_test_split"],
    ).train_test_split(
        X,
        y,
        test_size=0.20,
        random_state=RANDOM_STATE,
        stratify=y,
    )

    del X, y, df
    gc.collect()

    print("\n[4] Class-conditional analysis...")

    all_cardinality = []
    all_duplicates = []
    summary_rows = []

    for label in [BF, XSS]:
        mask = y_train == label
        X_class = X_train.loc[mask].copy()

        print(f"\n===== {label} =====")
        print("Rows:", len(X_class))

        cardinality, constants, duplicates = analyze_class(
            X_class, label
        )

        all_cardinality.append(cardinality)
        all_duplicates.append(duplicates)

        print("Constant features:", len(constants))
        print("Nonconstant features:", len(X_class.columns) - len(constants))
        print("Exact duplicate pairs:", len(duplicates))

        summary_rows.append({
            "class": label,
            "rows": len(X_class),
            "features": X_class.shape[1],
            "constant_features": len(constants),
            "nonconstant_features": (
                X_class.shape[1] - len(constants)
            ),
            "exact_duplicate_pairs": len(duplicates),
        })

        print("\nConstant features:")
        for feature in constants:
            print(" -", feature)

        print("\nExact duplicate pairs:")
        if duplicates.empty:
            print("None")
        else:
            print(duplicates.to_string(index=False))

        del X_class
        gc.collect()

    # Save reports
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    cardinality_df = pd.concat(
        all_cardinality, ignore_index=True
    )

    duplicates_df = pd.concat(
        all_duplicates, ignore_index=True
    )

    summary_df = pd.DataFrame(summary_rows)

    cardinality_df.to_csv(
        OUTPUT_DIR / "class_feature_cardinality.csv",
        index=False,
    )

    cardinality_df.loc[
        cardinality_df["is_constant"]
    ].to_csv(
        OUTPUT_DIR / "class_constant_features.csv",
        index=False,
    )

    duplicates_df.to_csv(
        OUTPUT_DIR / "class_exact_duplicates.csv",
        index=False,
    )

    summary_df.to_csv(
        OUTPUT_DIR / "class_audit_summary.csv",
        index=False,
    )

    print("\n" + "=" * 70)
    print("FINAL SUMMARY")
    print("=" * 70)
    print(summary_df.to_string(index=False))

    print("\nReports saved to:", OUTPUT_DIR.resolve())
    print("AUDIT COMPLETED.")


if __name__ == "__main__":
    main()
