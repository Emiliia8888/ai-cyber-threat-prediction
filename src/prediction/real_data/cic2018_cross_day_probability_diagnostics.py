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
)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder
from xgboost import XGBClassifier


DATA_DIR = Path.home() / "Desktop/CSE-CIC-IDS2018"

TRAIN_FILE = "Botnet-Friday-02-03-2018_TrafficForML_CICFlowMeter.parquet"

TEST_FILES = {
    "Bruteforce_Wednesday": "Bruteforce-Wednesday-14-02-2018_TrafficForML_CICFlowMeter.parquet",
    "DDoS_Tuesday": "DDoS1-Tuesday-20-02-2018_TrafficForML_CICFlowMeter.parquet",
    "DDoS_Wednesday": "DDoS2-Wednesday-21-02-2018_TrafficForML_CICFlowMeter.parquet",
    "DoS_Thursday": "DoS1-Thursday-15-02-2018_TrafficForML_CICFlowMeter.parquet",
    "DoS_Friday": "DoS2-Friday-16-02-2018_TrafficForML_CICFlowMeter.parquet",
    "Infiltration_Wednesday": "Infil1-Wednesday-28-02-2018_TrafficForML_CICFlowMeter.parquet",
    "Infiltration_Thursday": "Infil2-Thursday-01-03-2018_TrafficForML_CICFlowMeter.parquet",
}

OUT_DIR = Path("reports/cic2018_cross_day_probability_diagnostics")
OUT_DIR.mkdir(parents=True, exist_ok=True)

SEED = 42
THRESHOLDS = [0.001, 0.002, 0.003, 0.005, 0.01, 0.02, 0.05, 0.1, 0.2, 0.5]

NON_NEGATIVE_FEATURES = [
    "Fwd Header Length",
    "Fwd Seg Size Min",
    "Bwd Header Length",
    "Flow Duration",
    "Flow Packets/s",
    "Flow Bytes/s",
    "Fwd IAT Min",
]


def prepare_features(df, columns=None):
    X = df.drop(columns=["Label"]).copy()
    X = X.replace([np.inf, -np.inf], np.nan)

    for col in NON_NEGATIVE_FEATURES:
        if col in X.columns:
            X[col] = X[col].mask(X[col] < 0, np.nan)

    if columns is not None:
        X = X.reindex(columns=columns)

    return X


def build_model(X, scale_pos_weight):
    numeric = X.select_dtypes(include=np.number).columns.tolist()
    categorical = [c for c in X.columns if c not in numeric]

    transformers = [
        ("numeric", SimpleImputer(strategy="median"), numeric)
    ]

    if categorical:
        transformers.append((
            "categorical",
            Pipeline([
                ("imputer", SimpleImputer(strategy="most_frequent")),
                ("onehot", OneHotEncoder(handle_unknown="ignore")),
            ]),
            categorical,
        ))

    preprocessor = ColumnTransformer(transformers=transformers)

    classifier = XGBClassifier(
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
        ("model", classifier),
    ])


def distribution_rows(dataset, class_name, probabilities):
    quantiles = np.quantile(
        probabilities,
        [0, 0.01, 0.05, 0.10, 0.25, 0.50, 0.75, 0.90, 0.95, 0.99, 0.999, 1],
    )

    names = [
        "min", "p01", "p05", "p10", "p25", "median",
        "p75", "p90", "p95", "p99", "p99_9", "max",
    ]

    row = {
        "dataset": dataset,
        "class": class_name,
        "count": len(probabilities),
        "mean": float(np.mean(probabilities)),
        "std": float(np.std(probabilities)),
    }
    row.update(dict(zip(names, quantiles)))
    return row


def main():
    train_path = DATA_DIR / TRAIN_FILE
    if not train_path.exists():
        raise FileNotFoundError(train_path)

    print("Loading training data...")
    train = pd.read_parquet(train_path)
    train["Label"] = train["Label"].astype(str).str.strip()
    train = train[train["Label"].isin(["Benign", "Bot"])].reset_index(drop=True)

    y_train = (train["Label"] == "Bot").astype(int)
    X_train = prepare_features(train)
    feature_columns = X_train.columns.tolist()

    scale_pos_weight = (y_train == 0).sum() / (y_train == 1).sum()

    print(f"Training rows: {len(train)}")
    print(f"Training features: {len(feature_columns)}")
    print("Training XGBoost...")
    model = build_model(X_train, scale_pos_weight)
    model.fit(X_train, y_train)
    print("Training complete.")

    distribution_results = []
    threshold_results = []

    for dataset, filename in TEST_FILES.items():
        path = DATA_DIR / filename
        if not path.exists():
            print(f"WARNING: Missing file: {path}")
            continue

        print(f"\nAnalyzing {dataset}...")
        df = pd.read_parquet(path)
        df["Label"] = df["Label"].astype(str).str.strip()

        y = (df["Label"] != "Benign").astype(int).to_numpy()
        X = prepare_features(df, feature_columns)
        probabilities = model.predict_proba(X)[:, 1]

        benign_probs = probabilities[y == 0]
        attack_probs = probabilities[y == 1]

        distribution_results.append(
            distribution_rows(dataset, "Benign", benign_probs)
        )
        distribution_results.append(
            distribution_rows(dataset, "Attack", attack_probs)
        )

        for threshold in THRESHOLDS:
            predictions = (probabilities >= threshold).astype(int)
            tn, fp, fn, tp = confusion_matrix(
                y, predictions, labels=[0, 1]
            ).ravel()

            threshold_results.append({
                "dataset": dataset,
                "threshold": threshold,
                "accuracy": accuracy_score(y, predictions),
                "precision": precision_score(y, predictions, zero_division=0),
                "recall": recall_score(y, predictions, zero_division=0),
                "f1": f1_score(y, predictions, zero_division=0),
                "average_precision": average_precision_score(y, probabilities),
                "benign_detection_rate": fp / (fp + tn) if fp + tn else 0,
                "attack_detection_rate": tp / (tp + fn) if tp + fn else 0,
                "tn": tn,
                "fp": fp,
                "fn": fn,
                "tp": tp,
            })

        print(
            f"Benign median={np.median(benign_probs):.6f}, "
            f"p99={np.quantile(benign_probs, 0.99):.6f}"
        )
        print(
            f"Attack median={np.median(attack_probs):.6f}, "
            f"p90={np.quantile(attack_probs, 0.90):.6f}, "
            f"p99={np.quantile(attack_probs, 0.99):.6f}"
        )

        del df, X, y, probabilities

    distributions = pd.DataFrame(distribution_results)
    thresholds = pd.DataFrame(threshold_results)

    distributions.to_csv(OUT_DIR / "probability_distributions.csv", index=False)
    thresholds.to_csv(OUT_DIR / "threshold_metrics.csv", index=False)

    print("\n=== PROBABILITY DISTRIBUTIONS ===")
    print(distributions.to_string(index=False))

    print("\n=== THRESHOLD METRICS ===")
    print(
        thresholds[
            [
                "dataset", "threshold", "precision", "recall", "f1",
                "benign_detection_rate", "attack_detection_rate",
                "fp", "fn",
            ]
        ].to_string(index=False)
    )

    print(f"\nSaved reports to: {OUT_DIR}")


if __name__ == "__main__":
    main()
