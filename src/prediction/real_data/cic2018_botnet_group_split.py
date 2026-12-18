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
from sklearn.model_selection import GroupShuffleSplit
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder
from xgboost import XGBClassifier


DATA_PATH = (
    Path.home()
    / "Desktop/CSE-CIC-IDS2018/"
    / "Botnet-Friday-02-03-2018_TrafficForML_CICFlowMeter.parquet"
)

OUT_DIR = Path("reports/cic2018_botnet_group_split")
OUT_DIR.mkdir(parents=True, exist_ok=True)

SEED = 42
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
    print("Loading CIC-IDS2018...")
    df = pd.read_parquet(DATA_PATH)

    df["Label"] = df["Label"].astype(str).str.strip()
    df = df[df["Label"].isin(["Benign", "Bot"])].reset_index(drop=True)

    # Same subset used in previous stratified experiments.
    df = df.iloc[:231476].copy().reset_index(drop=True)

    y = (df["Label"] == "Bot").astype(int)
    X = df.drop(columns=["Label"]).replace([np.inf, -np.inf], np.nan)

    for col in NON_NEGATIVE_FEATURES:
        if col in X.columns:
            X[col] = X[col].mask(X[col] < 0, np.nan)

    # Identical feature rows receive the same group identifier.
    groups = pd.util.hash_pandas_object(
        X, index=False
    ).to_numpy()

    splitter = GroupShuffleSplit(
        n_splits=1,
        test_size=TEST_SIZE,
        random_state=SEED,
    )

    train_idx, test_idx = next(
        splitter.split(X, y, groups=groups)
    )

    X_train = X.iloc[train_idx].copy()
    X_test = X.iloc[test_idx].copy()
    y_train = y.iloc[train_idx].copy()
    y_test = y.iloc[test_idx].copy()

    train_groups = set(groups[train_idx])
    test_groups = set(groups[test_idx])
    overlap = train_groups.intersection(test_groups)

    print("\n=== GROUP SPLIT ===")
    print(f"Total rows: {len(X)}")
    print(f"Train rows: {len(X_train)}")
    print(f"Test rows: {len(X_test)}")
    print(f"Total unique groups: {len(np.unique(groups))}")
    print(f"Train unique groups: {len(train_groups)}")
    print(f"Test unique groups: {len(test_groups)}")
    print(f"Groups shared between train and test: {len(overlap)}")

    if overlap:
        raise RuntimeError("Group leakage detected: train/test overlap!")

    print("\nTrain class distribution:")
    print(y_train.value_counts().rename(index={0: "Benign", 1: "Bot"}))

    print("\nTest class distribution:")
    print(y_test.value_counts().rename(index={0: "Benign", 1: "Bot"}))

    if y_train.nunique() < 2 or y_test.nunique() < 2:
        raise RuntimeError("A split contains only one class.")

    scale_pos_weight = (
        (y_train == 0).sum() / (y_train == 1).sum()
    )

    print("\nTraining XGBoost...")
    pipeline = make_model(X_train, scale_pos_weight)
    pipeline.fit(X_train, y_train)

    probabilities = pipeline.predict_proba(X_test)[:, 1]
    predictions = (probabilities >= THRESHOLD).astype(int)

    tn, fp, fn, tp = confusion_matrix(
        y_test, predictions, labels=[0, 1]
    ).ravel()

    results = {
        "split": "GroupShuffleSplit",
        "seed": SEED,
        "threshold": THRESHOLD,
        "train_rows": len(X_train),
        "test_rows": len(X_test),
        "train_unique_groups": len(train_groups),
        "test_unique_groups": len(test_groups),
        "group_overlap": len(overlap),
        "train_bot": int((y_train == 1).sum()),
        "train_benign": int((y_train == 0).sum()),
        "test_bot": int((y_test == 1).sum()),
        "test_benign": int((y_test == 0).sum()),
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

    print("\n=== GROUP SPLIT RESULTS ===")
    print(pd.Series(results).to_string())

    output_path = OUT_DIR / "summary.csv"
    pd.DataFrame([results]).to_csv(output_path, index=False)

    print(f"\nSaved: {output_path}")


if __name__ == "__main__":
    main()
