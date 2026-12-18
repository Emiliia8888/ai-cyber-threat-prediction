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
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder
from xgboost import XGBClassifier


DATA_DIR = Path.home() / "Desktop/CSE-CIC-IDS2018"

TRAIN_FILE = (
    "Botnet-Friday-02-03-2018_TrafficForML_CICFlowMeter.parquet"
)

TEST_FILES = {
    "Bruteforce_Wednesday": (
        "Bruteforce-Wednesday-14-02-2018_TrafficForML_CICFlowMeter.parquet"
    ),
    "DDoS_Tuesday": (
        "DDoS1-Tuesday-20-02-2018_TrafficForML_CICFlowMeter.parquet"
    ),
    "DDoS_Wednesday": (
        "DDoS2-Wednesday-21-02-2018_TrafficForML_CICFlowMeter.parquet"
    ),
    "DoS_Thursday": (
        "DoS1-Thursday-15-02-2018_TrafficForML_CICFlowMeter.parquet"
    ),
    "DoS_Friday": (
        "DoS2-Friday-16-02-2018_TrafficForML_CICFlowMeter.parquet"
    ),
    "Infiltration_Wednesday": (
        "Infil1-Wednesday-28-02-2018_TrafficForML_CICFlowMeter.parquet"
    ),
    "Infiltration_Thursday": (
        "Infil2-Thursday-01-03-2018_TrafficForML_CICFlowMeter.parquet"
    ),
}

OUT_DIR = Path("reports/cic2018_cross_day_generalization")
OUT_DIR.mkdir(parents=True, exist_ok=True)

SEED = 42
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


def prepare_features(df, feature_columns=None):
    X = df.drop(columns=["Label"]).copy()
    X = X.replace([np.inf, -np.inf], np.nan)

    for col in NON_NEGATIVE_FEATURES:
        if col in X.columns:
            X[col] = X[col].mask(X[col] < 0, np.nan)

    if feature_columns is not None:
        X = X.reindex(columns=feature_columns)

    return X


def make_model(X_train, scale_pos_weight):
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
        random_state=SEED,
        n_jobs=-1,
        tree_method="hist",
    )

    return Pipeline([
        ("preprocessor", preprocessor),
        ("model", model),
    ])


def main():
    train_path = DATA_DIR / TRAIN_FILE

    if not train_path.exists():
        raise FileNotFoundError(train_path)

    print("Loading Botnet-Friday training data...")
    train_df = pd.read_parquet(train_path)
    train_df["Label"] = train_df["Label"].astype(str).str.strip()
    train_df = train_df[
        train_df["Label"].isin(["Benign", "Bot"])
    ].reset_index(drop=True)

    y_train = (train_df["Label"] == "Bot").astype(int)
    X_train = prepare_features(train_df)
    feature_columns = X_train.columns.tolist()

    print("\n=== TRAINING DATA ===")
    print(f"Rows: {len(train_df)}")
    print(f"Features: {len(feature_columns)}")
    print(
        y_train.value_counts().rename(
            index={0: "Benign", 1: "Bot"}
        ).to_string()
    )

    scale_pos_weight = (
        (y_train == 0).sum() / (y_train == 1).sum()
    )

    print("\nTraining XGBoost...")
    pipeline = make_model(X_train, scale_pos_weight)
    pipeline.fit(X_train, y_train)
    print("Training complete.")

    results = []

    for dataset_name, filename in TEST_FILES.items():
        test_path = DATA_DIR / filename

        if not test_path.exists():
            print(f"\nWARNING: File not found: {test_path}")
            continue

        print(f"\n=== TEST: {dataset_name} ===")
        test_df = pd.read_parquet(test_path)
        test_df["Label"] = test_df["Label"].astype(str).str.strip()

        # Every non-Benign label is treated as an attack.
        y_test = (test_df["Label"] != "Benign").astype(int)

        original_features = [
            col for col in test_df.columns if col != "Label"
        ]
        missing_features = [
            col for col in feature_columns
            if col not in original_features
        ]
        extra_features = [
            col for col in original_features
            if col not in feature_columns
        ]

        X_test = prepare_features(test_df, feature_columns)

        probabilities = pipeline.predict_proba(X_test)[:, 1]
        predictions = (probabilities >= THRESHOLD).astype(int)

        tn, fp, fn, tp = confusion_matrix(
            y_test, predictions, labels=[0, 1]
        ).ravel()

        row = {
            "dataset": dataset_name,
            "rows": len(test_df),
            "attack_rows": int((y_test == 1).sum()),
            "benign_rows": int((y_test == 0).sum()),
            "missing_features": len(missing_features),
            "extra_features": len(extra_features),
            "threshold": THRESHOLD,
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
        if missing_features:
            print("Missing columns:", missing_features)
        if extra_features:
            print("Ignored extra columns:", extra_features)

        del test_df, X_test, y_test, probabilities, predictions

    if not results:
        raise RuntimeError("No test datasets were evaluated.")

    results_df = pd.DataFrame(results)
    output_path = OUT_DIR / "summary.csv"
    results_df.to_csv(output_path, index=False)

    print("\n=== CROSS-DAY GENERALIZATION SUMMARY ===")
    print(
        results_df[
            [
                "dataset",
                "rows",
                "accuracy",
                "precision",
                "recall",
                "f1",
                "roc_auc",
                "average_precision",
                "fp",
                "fn",
            ]
        ].to_string(index=False)
    )

    print(f"\nSaved: {output_path}")


if __name__ == "__main__":
    main()
