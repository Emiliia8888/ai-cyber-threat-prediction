
from pathlib import Path
from itertools import combinations
import gc

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

from src.prediction.real_data.cic_clean_scenario_split import load_files
from src.prediction.real_data.cic_feature_engineering import add_cic_features
from src.prediction.real_data.cic_preprocessing import clean_invalid_values


# ------------------------------------------------------------
# CONFIGURATION
# ------------------------------------------------------------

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

MIN_CLASS_COUNT = 100
RANDOM_STATE = 42
TEST_SIZE = 0.20

BF = "Web Attack Brute Force"
XSS = "Web Attack XSS"

OUTPUT_DIR = Path("reports/cic_bf_xss_feature_redundancy")


# ------------------------------------------------------------
# LABEL NORMALIZATION
# ------------------------------------------------------------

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


# ------------------------------------------------------------
# NAN-AWARE EXACT EQUALITY
# ------------------------------------------------------------

def columns_are_equal(a, b):
    """
    Exact row-by-row equality.

    NaN in the same positions is treated as equal.
    No rounding or numerical tolerance is applied.
    """

    equal_values = a.eq(b).fillna(False)
    both_missing = a.isna() & b.isna()

    return bool((equal_values | both_missing).all())


# ------------------------------------------------------------
# FEATURE CARDINALITY
# ------------------------------------------------------------

def build_cardinality_report(X):
    rows = []

    for feature in X.columns:
        series = X[feature]

        unique_with_nan = int(
            series.nunique(dropna=False)
        )

        unique_without_nan = int(
            series.nunique(dropna=True)
        )

        missing_count = int(series.isna().sum())

        rows.append({
            "feature": feature,
            "dtype": str(series.dtype),
            "unique_values_including_nan": unique_with_nan,
            "unique_non_missing_values": unique_without_nan,
            "missing_count": missing_count,
            "missing_fraction": missing_count / len(series),
            "is_constant": unique_with_nan <= 1,
        })

    return (
        pd.DataFrame(rows)
        .sort_values(
            ["is_constant", "unique_values_including_nan", "feature"],
            ascending=[False, True, True],
        )
        .reset_index(drop=True)
    )


# ------------------------------------------------------------
# EXACT DUPLICATE PAIRS
# ------------------------------------------------------------

def find_exact_duplicate_pairs(X, features):
    rows = []

    for feature_a, feature_b in combinations(features, 2):
        if columns_are_equal(
            X[feature_a],
            X[feature_b],
        ):
            rows.append({
                "feature_a": feature_a,
                "feature_b": feature_b,
                "unique_values_a": int(
                    X[feature_a].nunique(dropna=False)
                ),
                "unique_values_b": int(
                    X[feature_b].nunique(dropna=False)
                ),
                "dtype_a": str(X[feature_a].dtype),
                "dtype_b": str(X[feature_b].dtype),
            })

    return pd.DataFrame(
        rows,
        columns=[
            "feature_a",
            "feature_b",
            "unique_values_a",
            "unique_values_b",
            "dtype_a",
            "dtype_b",
        ],
    )


# ------------------------------------------------------------
# MAIN
# ------------------------------------------------------------

def main():

    print("=" * 70)
    print("CIC-IDS2017 BF/XSS FEATURE REDUNDANCY AUDIT")
    print("=" * 70)

    # 1. Load data
    print("\n[1] Loading CIC-IDS2017...")

    df = load_files(FILES)

    print("Initial rows:", len(df))

    # 2. Normalize labels
    print("\n[2] Normalizing labels...")

    df = normalize_labels(df)

    # 3. Remove duplicate rows
    before = len(df)

    df = df.drop_duplicates().copy()

    print("Duplicate rows removed:", before - len(df))
    print("Rows after deduplication:", len(df))

    # 4. Remove rare classes
    print("\n[3] Removing rare classes...")

    counts = df["Label"].value_counts()

    rare_classes = counts[
        counts < MIN_CLASS_COUNT
    ].index.tolist()

    print("Rare classes:", rare_classes)

    df = df[
        ~df["Label"].isin(rare_classes)
    ].copy()

    print("Rows after rare-class filtering:", len(df))

    # 5. Clean and engineer features
    print("\n[4] Cleaning and engineering features...")

    df = clean_invalid_values(df)
    df = add_cic_features(df)

    print("Full dataset shape after engineering:", df.shape)

    # 6. Split exactly as in the original experiment
    print("\n[5] Reproducing original train/test split...")

    X = df.drop(columns=["Label"])
    y = df["Label"]

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=TEST_SIZE,
        random_state=RANDOM_STATE,
        stratify=y,
    )

    del X, y, X_test, y_test, df
    gc.collect()

    print("Training partition rows:", len(X_train))

    # 7. Keep only BF and XSS in training partition
    print("\n[6] Selecting BF and XSS...")

    mask = y_train.isin([BF, XSS])

    X_bf_xss = X_train.loc[mask].copy()
    y_bf_xss = y_train.loc[mask].copy()

    del X_train, y_train, mask
    gc.collect()

    print("BF/XSS rows:", len(X_bf_xss))
    print("BF rows:", int((y_bf_xss == BF).sum()))
    print("XSS rows:", int((y_bf_xss == XSS).sum()))
    print("Feature count:", X_bf_xss.shape[1])

    # 8. Feature cardinality
    print("\n[7] Calculating feature cardinality...")

    cardinality = build_cardinality_report(X_bf_xss)

    constant_features = cardinality.loc[
        cardinality["is_constant"],
        "feature",
    ].tolist()

    nonconstant_features = cardinality.loc[
        ~cardinality["is_constant"],
        "feature",
    ].tolist()

    print("Total features:", len(cardinality))
    print("Constant features:", len(constant_features))
    print("Nonconstant features:", len(nonconstant_features))

    # 9. Exact duplicates among all features
    print("\n[8] Finding exact duplicates among ALL features...")

    all_features = X_bf_xss.columns.tolist()

    duplicates_all = find_exact_duplicate_pairs(
        X_bf_xss,
        all_features,
    )

    print("Exact duplicate pairs (all):", len(duplicates_all))

    # 10. Exact duplicates among nonconstant features
    print("\n[9] Finding exact duplicates among NONCONSTANT features...")

    duplicates_nonconstant = find_exact_duplicate_pairs(
        X_bf_xss,
        nonconstant_features,
    )

    print(
        "Exact duplicate pairs (nonconstant):",
        len(duplicates_nonconstant),
    )

    # 11. Save reports
    print("\n[10] Saving reports...")

    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    cardinality.to_csv(
        OUTPUT_DIR / "feature_cardinality.csv",
        index=False,
    )

    cardinality.loc[
        cardinality["is_constant"]
    ].to_csv(
        OUTPUT_DIR / "constant_features.csv",
        index=False,
    )

    duplicates_all.to_csv(
        OUTPUT_DIR / "exact_duplicates_all.csv",
        index=False,
    )

    duplicates_nonconstant.to_csv(
        OUTPUT_DIR / "exact_duplicates_nonconstant.csv",
        index=False,
    )

    summary = pd.DataFrame([{
        "rows": len(X_bf_xss),
        "features": X_bf_xss.shape[1],
        "bf_rows": int((y_bf_xss == BF).sum()),
        "xss_rows": int((y_bf_xss == XSS).sum()),
        "constant_features": len(constant_features),
        "nonconstant_features": len(nonconstant_features),
        "exact_duplicate_pairs_all": len(duplicates_all),
        "exact_duplicate_pairs_nonconstant": len(
            duplicates_nonconstant
        ),
    }])

    summary.to_csv(
        OUTPUT_DIR / "audit_summary.csv",
        index=False,
    )

    # 12. Print detailed results
    print("\n" + "=" * 70)
    print("AUDIT SUMMARY")
    print("=" * 70)

    print(summary.to_string(index=False))

    print("\nCONSTANT FEATURES:")

    for feature in constant_features:
        print(" -", feature)

    print("\nEXACT DUPLICATES AMONG NONCONSTANT FEATURES:")

    if duplicates_nonconstant.empty:
        print("None found.")
    else:
        print(
            duplicates_nonconstant.to_string(index=False)
        )

    print("\nReports saved to:", OUTPUT_DIR.resolve())
    print("\nAUDIT COMPLETED.")


if __name__ == "__main__":
    main()
