from pathlib import Path

import numpy as np
import pandas as pd

from sklearn.compose import ColumnTransformer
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
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder
from xgboost import XGBClassifier


DATA_PATH = (
    Path.home()
    / "Desktop/CSE-CIC-IDS2018/"
    / "Botnet-Friday-02-03-2018_TrafficForML_CICFlowMeter.parquet"
)
OUT_DIR = Path("reports/cic2018_botnet_seed_stability")
OUT_DIR.mkdir(parents=True, exist_ok=True)

SEEDS = [7, 21, 42, 84, 123]
TEST_SIZE = 0.20
THRESHOLD = 0.5

NON_NEGATIVE_FEATURES = [
    "Fwd Header Length",
    "Fwd Seg Size Min",
    "Bwd Header Length",
    "Flow Duration",
    "Flow Packets/s",
    "Flow Bytes/s",
    "Fwd IAT Min",
]


def make_model(X_train, scale_pos_weight, seed):
    numeric_cols = X_train.select_dtypes(include=np.number).columns.tolist()
    categorical_cols = [
        col for col in X_train.columns if col not in numeric_cols
    ]

    transformers = [
        (
            "numeric",
            Pipeline([
                ("imputer", SimpleImputer(strategy="median")),
            ]),
            numeric_cols,
        ),
    ]

    if categorical_cols:
        transformers.append((
            "categorical",
            Pipeline([
                ("imputer", SimpleImputer(strategy="most_frequent")),
                ("onehot", OneHotEncoder(handle_unknown="ignore")),
            ]),
            categorical_cols,
        ))

    preprocessor = ColumnTransformer(transformers=transformers)

    model = XGBClassifier(
        n_estimators=200,
        max_depth=6,
        learning_rate=0.1,
        subsample=0.8,
        colsample_bytree=0.8,
        objective="binary:logistic",
        eval_metric="logloss",
        scale_pos_weight=scale_pos_weight,
        random_state=seed,
        n_jobs=-1,
        tree_method="hist",
    )

    return Pipeline([
        ("preprocessor", preprocessor),
        ("model", model),
    ])


def main():
    print("Loading CIC-IDS2018...")
    df = pd.read_parquet(DATA_PATH)

    df["Label"] = df["Label"].astype(str).str.strip()
    df = df[df["Label"].isin(["Benign", "Bot"])].reset_index(drop=True)
    df = df.iloc[:231476].copy().reset_index(drop=True)

    y = (df["Label"] == "Bot").astype(int)
    X = df.drop(columns=["Label"]).replace([np.inf, -np.inf], np.nan)

    for col in NON_NEGATIVE_FEATURES:
        if col in X.columns:
            X[col] = X[col].mask(X[col] < 0, np.nan)

    results = []

    for seed in SEEDS:
        print(f"\n=== RANDOM STATE {seed} ===")

        X_train, X_test, y_train, y_test = train_test_split(
            X,
            y,
            test_size=TEST_SIZE,
            random_state=seed,
            stratify=y,
        )

        scale_pos_weight = (y_train == 0).sum() / (y_train == 1).sum()

        pipeline = make_model(X_train, scale_pos_weight, seed)
        pipeline.fit(X_train, y_train)

        probabilities = pipeline.predict_proba(X_test)[:, 1]
        predictions = (probabilities >= THRESHOLD).astype(int)

        tn, fp, fn, tp = confusion_matrix(
            y_test, predictions, labels=[0, 1]
        ).ravel()

        row = {
            "random_state": seed,
            "accuracy": accuracy_score(y_test, predictions),
            "precision": precision_score(
                y_test, predictions, zero_division=0
            ),
            "recall": recall_score(
                y_test, predictions, zero_division=0
            ),
            "f1": f1_score(y_test, predictions, zero_division=0),
            "roc_auc": roc_auc_score(y_test, probabilities),
            "average_precision": average_precision_score(
                y_test, probabilities
            ),
            "tn": tn,
            "fp": fp,
            "fn": fn,
            "tp": tp,
        }

        results.append(row)
        print(pd.Series(row).to_string())

    results_df = pd.DataFrame(results)
    results_df.to_csv(OUT_DIR / "seed_results.csv", index=False)

    metrics = [
        "accuracy", "precision", "recall", "f1",
        "roc_auc", "average_precision",
    ]
    summary = results_df[metrics].agg(["mean", "std", "min", "max"])
    summary.to_csv(OUT_DIR / "summary.csv")

    print("\n=== RESULTS BY SEED ===")
    print(results_df.to_string(index=False))
    print("\n=== METRIC STABILITY ===")
    print(summary.to_string())
    print(f"\nSaved results to: {OUT_DIR}")


if __name__ == "__main__":
    main()
