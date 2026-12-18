from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd
from xgboost import XGBClassifier
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    precision_score,
    recall_score,
    average_precision_score,
    roc_auc_score,
)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder


DATA_DIR = Path.home() / "Desktop" / "CIC-IDS2017"
REPORT_DIR = Path("reports")
MAX_PER_LABEL_PER_FILE = 10_000
SEED = 42

FILES_BY_DAY = {
    "Monday": ["Benign-Monday-no-metadata.parquet"],
    "Tuesday": ["Bruteforce-Tuesday-no-metadata.parquet"],
    "Wednesday": ["DoS-Wednesday-no-metadata.parquet"],
    "Thursday": [
        "Infiltration-Thursday-no-metadata.parquet",
        "WebAttacks-Thursday-no-metadata.parquet",
    ],
    "Friday": [
        "Botnet-Friday-no-metadata.parquet",
        "DDoS-Friday-no-metadata.parquet",
        "Portscan-Friday-no-metadata.parquet",
    ],
}


def load_sample(filename):
    path = DATA_DIR / filename
    print(f"Loading {filename}...", flush=True)

    df = pd.read_parquet(path)
    df.columns = df.columns.str.strip()
    df["Label"] = (
        df["Label"].astype(str).str.strip().str.replace(r"\s+", " ", regex=True)
    )

    parts = []
    for _, group in df.groupby("Label", sort=False):
        parts.append(
            group.sample(
                n=min(len(group), MAX_PER_LABEL_PER_FILE),
                random_state=SEED,
            )
        )

    result = pd.concat(parts, ignore_index=True)
    result["_source_file"] = filename
    print(f"  Sampled {len(result):,} rows", flush=True)
    return result


def prepare_features(train_df, test_df):
    X_train = train_df.drop(
        columns=["Label", "_source_file"], errors="ignore"
    ).copy()
    X_test = test_df.drop(
        columns=["Label", "_source_file"], errors="ignore"
    ).copy()

    # Ensure both dataframes use exactly the training feature schema.
    X_test = X_test.reindex(columns=X_train.columns)

    X_train = X_train.replace([np.inf, -np.inf], np.nan)
    X_test = X_test.replace([np.inf, -np.inf], np.nan)

    non_negative = [
        "Fwd Header Length", "Fwd Seg Size Min", "Bwd Header Length",
        "Flow Duration", "Flow Packets/s", "Flow Bytes/s", "Fwd IAT Min",
    ]
    for col in non_negative:
        if col in X_train.columns:
            X_train.loc[X_train[col] < 0, col] = np.nan
            X_test.loc[X_test[col] < 0, col] = np.nan

    categorical = X_train.select_dtypes(
        include=["object", "category", "bool"]
    ).columns.tolist()
    numeric = [c for c in X_train.columns if c not in categorical]

    transformers = []
    if numeric:
        transformers.append((
            "numeric",
            Pipeline([("imputer", SimpleImputer(strategy="median"))]),
            numeric,
        ))
    if categorical:
        transformers.append((
            "categorical",
            Pipeline([
                ("imputer", SimpleImputer(strategy="most_frequent")),
                ("onehot", OneHotEncoder(handle_unknown="ignore")),
            ]),
            categorical,
        ))

    prep = ColumnTransformer(transformers=transformers)
    X_train_p = prep.fit_transform(X_train)
    X_test_p = prep.transform(X_test)

    return X_train_p, X_test_p


def train_and_evaluate(name, train_df, test_df):
    print(f"\n{'=' * 65}\n{name}\n{'=' * 65}", flush=True)

    y_train = (train_df["Label"] != "Benign").astype("int8")
    y_test = (test_df["Label"] != "Benign").astype("int8")

    print(
        f"Train: {len(train_df):,}; test: {len(test_df):,}; "
        f"test attack rate: {y_test.mean():.4f}",
        flush=True,
    )

    X_train, X_test = prepare_features(train_df, test_df)
    weight = (y_train == 0).sum() / max((y_train == 1).sum(), 1)

    model = XGBClassifier(
        n_estimators=200,
        max_depth=6,
        learning_rate=0.1,
        subsample=0.8,
        colsample_bytree=0.8,
        objective="binary:logistic",
        eval_metric="logloss",
        scale_pos_weight=weight,
        random_state=SEED,
        n_jobs=-1,
        tree_method="hist",
    )

    start = perf_counter()
    model.fit(X_train, y_train)
    elapsed = perf_counter() - start

    probs = model.predict_proba(X_test)[:, 1]
    pred = (probs >= 0.5).astype("int8")

    result = {
        "experiment": name,
        "train_rows": len(train_df),
        "test_rows": len(test_df),
        "accuracy": accuracy_score(y_test, pred),
        "macro_f1": f1_score(y_test, pred, average="macro", zero_division=0),
        "attack_precision": precision_score(y_test, pred, zero_division=0),
        "attack_recall": recall_score(y_test, pred, zero_division=0),
        "attack_f1": f1_score(y_test, pred, zero_division=0),
        "pr_auc": average_precision_score(y_test, probs),
        "roc_auc": roc_auc_score(y_test, probs),
        "threshold": 0.5,
        "training_seconds": elapsed,
    }

    for key, value in result.items():
        print(
            f"{key}: {value:.4f}" if isinstance(value, (float, np.floating))
            else f"{key}: {value}",
            flush=True,
        )
    return result


def main():
    REPORT_DIR.mkdir(exist_ok=True)

    frames = {}
    for day, filenames in FILES_BY_DAY.items():
        frames[day] = pd.concat(
            [load_sample(filename) for filename in filenames],
            ignore_index=True,
        )

    friday_test = frames["Friday"]

    # All models are tested on exactly the same Friday sample.
    experiments = [
        ("A_Monday_Tuesday", ["Monday", "Tuesday"]),
        ("B_Monday_to_Wednesday", ["Monday", "Tuesday", "Wednesday"]),
        (
            "C_Monday_to_Thursday",
            ["Monday", "Tuesday", "Wednesday", "Thursday"],
        ),
    ]

    results = []
    for name, days in experiments:
        train_df = pd.concat([frames[d] for d in days], ignore_index=True)
        results.append(train_and_evaluate(name, train_df, friday_test))

    report = pd.DataFrame(results)
    output = REPORT_DIR / "cic_training_days_comparison.csv"
    report.to_csv(output, index=False)

    print("\n=== FINAL COMPARISON ON THE SAME FRIDAY TEST ===")
    print(report[[
        "experiment", "train_rows", "accuracy", "macro_f1",
        "attack_precision", "attack_recall", "pr_auc", "roc_auc",
    ]].to_string(index=False))
    print(f"\nSaved: {output}")


if __name__ == "__main__":
    main()
