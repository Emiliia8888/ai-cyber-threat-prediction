from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd
from xgboost import XGBClassifier

from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    classification_report,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder


DATA_DIR = Path.home() / "Desktop" / "CIC-IDS2017"
REPORT_DIR = Path("reports")
TARGET = "Label"
MAX_PER_LABEL_PER_FILE = 10_000
RANDOM_STATE = 42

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

FRIDAY_FILES = {
    "Botnet-Friday-no-metadata.parquet",
    "DDoS-Friday-no-metadata.parquet",
    "Portscan-Friday-no-metadata.parquet",
}


def load_sample(filename):
    path = DATA_DIR / filename
    if not path.exists():
        raise FileNotFoundError(f"Missing dataset file: {path}")

    print(f"\nLoading {filename}")
    df = pd.read_parquet(path)
    df.columns = df.columns.str.strip()

    if TARGET not in df.columns:
        raise ValueError(f"{TARGET!r} column missing from {filename}")

    # Normalize label whitespace before stratified sampling.
    df[TARGET] = (
        df[TARGET].astype(str)
        .str.strip()
        .str.replace(r"\s+", " ", regex=True)
    )

    # Keep a bounded, label-stratified sample from each file.
    parts = []
    for _, group in df.groupby(TARGET, sort=False):
        n = min(len(group), MAX_PER_LABEL_PER_FILE)
        parts.append(
            group.sample(n=n, random_state=RANDOM_STATE)
        )

    sampled = pd.concat(parts, ignore_index=True)
    sampled["_source_file"] = filename

    print(f"Original rows: {len(df):,}")
    print(f"Sampled rows:  {len(sampled):,}")
    print("Labels:", sampled[TARGET].value_counts().to_dict())

    return sampled


def prepare_xy(df):
    df = df.copy()

    # Binary target: Benign=0, every attack label=1.
    y = (df[TARGET] != "Benign").astype("int8")

    X = df.drop(columns=[TARGET, "_source_file"], errors="ignore")

    # Remove columns that are entirely empty.
    X = X.dropna(axis=1, how="all")

    # Replace infinities and invalid negative values in known
    # non-negative CIC flow features with NaN for imputation.
    X = X.replace([np.inf, -np.inf], np.nan)

    non_negative = [
        "Fwd Header Length",
        "Fwd Seg Size Min",
        "Bwd Header Length",
        "Flow Duration",
        "Flow Packets/s",
        "Flow Bytes/s",
        "Fwd IAT Min",
    ]
    for col in non_negative:
        if col in X.columns:
            X.loc[X[col] < 0, col] = np.nan

    # Convert numeric-looking object columns when possible.
    for col in X.select_dtypes(include=["object"]).columns:
        converted = pd.to_numeric(X[col], errors="coerce")
        if converted.notna().mean() > 0.98:
            X[col] = converted

    categorical = X.select_dtypes(
        include=["object", "category", "bool"]
    ).columns.tolist()
    numeric = [c for c in X.columns if c not in categorical]

    transformers = []
    if numeric:
        transformers.append(
            (
                "numeric",
                Pipeline([
                    ("imputer", SimpleImputer(strategy="median")),
                ]),
                numeric,
            )
        )

    if categorical:
        transformers.append(
            (
                "categorical",
                Pipeline([
                    (
                        "imputer",
                        SimpleImputer(strategy="most_frequent"),
                    ),
                    (
                        "onehot",
                        OneHotEncoder(
                            handle_unknown="ignore",
                            sparse_output=True,
                        ),
                    ),
                ]),
                categorical,
            )
        )

    preprocessor = ColumnTransformer(
        transformers=transformers,
        remainder="drop",
    )

    return X, y, preprocessor


def evaluate(name, train_df, test_df):
    print(f"\n{'=' * 72}")
    print(name)
    print(f"{'=' * 72}")

    X_train, y_train, preprocessor = prepare_xy(train_df)
    X_test, y_test, _ = prepare_xy(test_df)

    # Align test columns to the training schema.
    X_test = X_test.reindex(columns=X_train.columns)

    print(f"Train rows: {len(X_train):,}")
    print(f"Test rows:  {len(X_test):,}")
    print(f"Training attack prevalence: {y_train.mean():.4f}")
    print(f"Test attack prevalence:     {y_test.mean():.4f}")

    print("Preprocessing features...")
    X_train_p = preprocessor.fit_transform(X_train)
    X_test_p = preprocessor.transform(X_test)

    positives = int(y_train.sum())
    negatives = int((y_train == 0).sum())
    scale_pos_weight = negatives / max(positives, 1)

    model = XGBClassifier(
        n_estimators=200,
        max_depth=6,
        learning_rate=0.1,
        subsample=0.8,
        colsample_bytree=0.8,
        objective="binary:logistic",
        eval_metric="logloss",
        scale_pos_weight=scale_pos_weight,
        random_state=RANDOM_STATE,
        n_jobs=-1,
        tree_method="hist",
    )

    print("Training XGBoost...")
    start = perf_counter()
    model.fit(X_train_p, y_train)
    elapsed = perf_counter() - start

    probabilities = model.predict_proba(X_test_p)[:, 1]
    predictions = (probabilities >= 0.5).astype("int8")

    metrics = {
        "experiment": name,
        "train_rows": len(X_train),
        "test_rows": len(X_test),
        "train_attack_rate": float(y_train.mean()),
        "test_attack_rate": float(y_test.mean()),
        "accuracy": accuracy_score(y_test, predictions),
        "macro_f1": f1_score(
            y_test, predictions, average="macro", zero_division=0
        ),
        "attack_precision": precision_score(
            y_test, predictions, zero_division=0
        ),
        "attack_recall": recall_score(
            y_test, predictions, zero_division=0
        ),
        "attack_f1": f1_score(
            y_test, predictions, pos_label=1, zero_division=0
        ),
        "pr_auc_average_precision": average_precision_score(
            y_test, probabilities
        ),
        "roc_auc": (
            roc_auc_score(y_test, probabilities)
            if y_test.nunique() == 2
            else np.nan
        ),
        "threshold": 0.5,
        "training_seconds": elapsed,
    }

    print("\nMetrics:")
    for key, value in metrics.items():
        if isinstance(value, (float, np.floating)):
            print(f"{key}: {value:.4f}")
        else:
            print(f"{key}: {value}")

    print("\nClassification report:")
    print(
        classification_report(
            y_test,
            predictions,
            labels=[0, 1],
            target_names=["benign", "attack"],
            digits=4,
            zero_division=0,
        )
    )

    return metrics


def main():
    REPORT_DIR.mkdir(parents=True, exist_ok=True)

    samples = []
    for filename in FILES:
        samples.append(load_sample(filename))

    all_data = pd.concat(samples, ignore_index=True)
    del samples

    # Experiment A: random split over the combined sample from all days.
    random_train, random_test = train_test_split(
        all_data,
        test_size=0.2,
        random_state=RANDOM_STATE,
        stratify=(all_data[TARGET] != "Benign").astype("int8"),
    )

    random_metrics = evaluate(
        "A_random_split_all_days",
        random_train,
        random_test,
    )

    # Experiment B: train on Monday–Thursday, test on Friday files.
    train_df = all_data[
        ~all_data["_source_file"].isin(FRIDAY_FILES)
    ].copy()
    friday_df = all_data[
        all_data["_source_file"].isin(FRIDAY_FILES)
    ].copy()

    friday_metrics = evaluate(
        "B_train_mon_thu_test_friday",
        train_df,
        friday_df,
    )

    results = pd.DataFrame([random_metrics, friday_metrics])
    output = REPORT_DIR / "cic_all_days_random_vs_friday.csv"
    results.to_csv(output, index=False)

    print(f"\nSaved comparison report: {output}")
    print("\n=== FINAL COMPARISON ===")
    print(
        results[
            [
                "experiment",
                "accuracy",
                "macro_f1",
                "attack_precision",
                "attack_recall",
                "pr_auc_average_precision",
            ]
        ].to_string(index=False)
    )


if __name__ == "__main__":
    main()
