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

OUT_DIR = Path("reports/cic2018_botnet_feature_groups")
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

FEATURE_GROUPS = {
    "all_features": None,
    "only_RST_ECE": [
        "RST Flag Count",
        "ECE Flag Count",
    ],
    "only_flow_rates": [
        "Flow Bytes/s",
        "Flow Packets/s",
    ],
    "only_four_features": [
        "RST Flag Count",
        "ECE Flag Count",
        "Flow Bytes/s",
        "Flow Packets/s",
    ],
    "without_four_features": [
        "RST Flag Count",
        "ECE Flag Count",
        "Flow Bytes/s",
        "Flow Packets/s",
    ],
}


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
    df = df.iloc[:231476].copy().reset_index(drop=True)

    y = (df["Label"] == "Bot").astype(int)
    X = df.drop(columns=["Label"]).replace([np.inf, -np.inf], np.nan)

    for col in NON_NEGATIVE_FEATURES:
        if col in X.columns:
            X[col] = X[col].mask(X[col] < 0, np.nan)

    required_features = {
        "RST Flag Count",
        "ECE Flag Count",
        "Flow Bytes/s",
        "Flow Packets/s",
    }
    missing = required_features - set(X.columns)
    if missing:
        raise ValueError(f"Missing required features: {sorted(missing)}")

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=TEST_SIZE,
        random_state=SEED,
        stratify=y,
    )

    print("\n=== FIXED STRATIFIED SPLIT ===")
    print(f"Train rows: {len(X_train)}")
    print(f"Test rows: {len(X_test)}")
    print(f"Train Bot rows: {(y_train == 1).sum()}")
    print(f"Test Bot rows: {(y_test == 1).sum()}")

    scale_pos_weight = (y_train == 0).sum() / (y_train == 1).sum()
    results = []

    for name, feature_list in FEATURE_GROUPS.items():
        print(f"\n=== {name} ===")

        if name == "without_four_features":
            selected_cols = [
                col for col in X.columns if col not in feature_list
            ]
        elif feature_list is None:
            selected_cols = X.columns.tolist()
        else:
            selected_cols = feature_list

        X_train_selected = X_train[selected_cols]
        X_test_selected = X_test[selected_cols]

        pipeline = make_model(X_train_selected, scale_pos_weight)
        pipeline.fit(X_train_selected, y_train)

        probabilities = pipeline.predict_proba(X_test_selected)[:, 1]
        predictions = (probabilities >= THRESHOLD).astype(int)

        tn, fp, fn, tp = confusion_matrix(
            y_test, predictions, labels=[0, 1]
        ).ravel()

        row = {
            "experiment": name,
            "features": ", ".join(selected_cols),
            "n_features": len(selected_cols),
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
        print(pd.Series(row).drop("features").to_string())

    results_df = pd.DataFrame(results)
    output_path = OUT_DIR / "summary.csv"
    results_df.to_csv(output_path, index=False)

    print("\n=== FEATURE GROUP COMPARISON ===")
    print(
        results_df[
            [
                "experiment",
                "n_features",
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
