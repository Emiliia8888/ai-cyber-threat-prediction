from pathlib import Path

import joblib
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
    / "Desktop"
    / "CSE-CIC-IDS2018"
    / "Botnet-Friday-02-03-2018_TrafficForML_CICFlowMeter.parquet"
)

ORIGINAL_ARTIFACT = Path("models/cic_botnet_binary_experiment.joblib")
MODEL_DIR = Path("models")
REPORT_DIR = Path("reports")

SEED = 42
TEST_SIZE = 0.30
THRESHOLDS = [0.005, 0.01, 0.05, 0.20, 0.50]

NON_NEGATIVE_FEATURES = [
    "Fwd Header Length",
    "Fwd Seg Size Min",
    "Bwd Header Length",
    "Flow Duration",
    "Flow Packets/s",
    "Flow Bytes/s",
    "Fwd IAT Min",
]


def clean_features(df):
    X = df.drop(columns=["Label"]).copy()
    X.columns = X.columns.str.strip()

    X = X.replace([np.inf, -np.inf], np.nan)

    for col in NON_NEGATIVE_FEATURES:
        if col in X.columns:
            X.loc[X[col] < 0, col] = np.nan

    return X


def build_preprocessor(X):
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
                    ("imputer", SimpleImputer(strategy="median"))
                ]),
                numeric,
            )
        )

    if categorical:
        transformers.append(
            (
                "categorical",
                Pipeline([
                    ("imputer", SimpleImputer(strategy="most_frequent")),
                    ("onehot", OneHotEncoder(handle_unknown="ignore")),
                ]),
                categorical,
            )
        )

    return ColumnTransformer(transformers=transformers)


def calculate_metrics(y_true, probabilities, threshold):
    predictions = (probabilities >= threshold).astype("int8")

    tn, fp, fn, tp = confusion_matrix(
        y_true, predictions, labels=[0, 1]
    ).ravel()

    return {
        "threshold": threshold,
        "accuracy": accuracy_score(y_true, predictions),
        "macro_f1": f1_score(
            y_true, predictions, average="macro", zero_division=0
        ),
        "attack_precision": precision_score(
            y_true, predictions, zero_division=0
        ),
        "attack_recall": recall_score(
            y_true, predictions, zero_division=0
        ),
        "attack_f1": f1_score(
            y_true, predictions, zero_division=0
        ),
        "benign_fpr": fp / max(tn + fp, 1),
        "tn": int(tn),
        "fp": int(fp),
        "fn": int(fn),
        "tp": int(tp),
        "roc_auc": roc_auc_score(y_true, probabilities),
        "average_precision": average_precision_score(
            y_true, probabilities
        ),
    }


def main():
    print(f"Loading: {DATA_PATH}", flush=True)

    if not DATA_PATH.exists():
        raise FileNotFoundError(DATA_PATH)

    df = pd.read_parquet(DATA_PATH)
    df.columns = df.columns.str.strip()

    if "Label" not in df.columns:
        raise ValueError("Dataset does not contain a Label column.")

    df["Label"] = (
        df["Label"].astype(str).str.strip()
        .str.replace(r"\s+", " ", regex=True)
    )

    print("\nOriginal labels:")
    print(df["Label"].value_counts().to_string())

    # This diagnostic is specifically for Bot versus Benign.
    df = df.loc[df["Label"].isin(["Benign", "Bot"])].copy()
    df = df.reset_index(drop=True)

    y = (df["Label"] == "Bot").astype("int8").to_numpy()

    # Stratified split. The held-out rows are not used to fit
    # the in-domain model or its preprocessing.
    train_idx, test_idx = train_test_split(
        np.arange(len(df)),
        test_size=TEST_SIZE,
        random_state=SEED,
        stratify=y,
    )

    train_df = df.iloc[train_idx].copy()
    test_df = df.iloc[test_idx].copy()

    y_train = (
        train_df["Label"] == "Bot"
    ).astype("int8").to_numpy()

    y_test = (
        test_df["Label"] == "Bot"
    ).astype("int8").to_numpy()

    print("\n=== SPLIT ===")
    print("Train rows:", len(train_df))
    print("Test rows:", len(test_df))
    print("\nTrain labels:")
    print(train_df["Label"].value_counts().to_string())
    print("\nTest labels:")
    print(test_df["Label"].value_counts().to_string())

    X_train_df = clean_features(train_df)
    X_test_df = clean_features(test_df)
    X_test_df = X_test_df.reindex(columns=X_train_df.columns)

    prep = build_preprocessor(X_train_df)

    print("\nFitting CIC-IDS2018 preprocessor...", flush=True)
    X_train = prep.fit_transform(X_train_df)
    X_test = prep.transform(X_test_df)

    weight = (
        (y_train == 0).sum()
        / max((y_train == 1).sum(), 1)
    )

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

    print("\nTraining CIC-IDS2018 in-domain model...", flush=True)
    model.fit(X_train, y_train)

    p_in_domain = model.predict_proba(X_test)[:, 1]

    # Keep the new artifact separate from the original CIC-IDS2017 model.
    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    artifact_path = MODEL_DIR / "cic2018_botnet_in_domain_diagnostic.joblib"

    joblib.dump(
        {
            "model": model,
            "preprocessor": prep,
            "feature_columns": X_train_df.columns.tolist(),
            "threshold": 0.5,
            "positive_class": "Bot",
            "negative_class": "Benign",
            "seed": SEED,
            "dataset": "CIC-IDS2018 Botnet Friday",
            "purpose": "in-domain diagnostic; not production validated",
        },
        artifact_path,
    )
    print(f"\nSaved diagnostic model: {artifact_path}", flush=True)

    predictions = pd.DataFrame({
        "actual_label": test_df["Label"].to_numpy(),
        "actual_attack": y_test,
        "in_domain_probability": p_in_domain,
    })

    # Evaluate the original CIC-IDS2017 model on the same held-out
    # CIC-IDS2018 rows, if its artifact is available.
    if ORIGINAL_ARTIFACT.exists():
        print("\nLoading original CIC-IDS2017 model...", flush=True)

        original = joblib.load(ORIGINAL_ARTIFACT)
        original_columns = original["feature_columns"]

        X_original = clean_features(test_df)
        missing = sorted(set(original_columns) - set(X_original.columns))
        extra = sorted(set(X_original.columns) - set(original_columns))

        print("Missing original features:", missing)
        print("Extra CIC-IDS2018 features:", extra)

        X_original = X_original.reindex(columns=original_columns)
        X_original_transformed = original["preprocessor"].transform(
            X_original
        )
        p_original = original["model"].predict_proba(
            X_original_transformed
        )[:, 1]

        predictions["original_cic2017_probability"] = p_original

    REPORT_DIR.mkdir(parents=True, exist_ok=True)

    prediction_path = (
        REPORT_DIR / "cic2018_botnet_in_domain_predictions.csv"
    )
    predictions.to_csv(prediction_path, index=False)

    metric_rows = []

    probability_columns = ["in_domain_probability"]
    if "original_cic2017_probability" in predictions.columns:
        probability_columns.append("original_cic2017_probability")

    for column in probability_columns:
        print(f"\n=== {column} ===")

        probabilities = predictions[column].to_numpy()

        for threshold in THRESHOLDS:
            metrics = calculate_metrics(
                y_test, probabilities, threshold
            )
            metrics["model"] = column
            metric_rows.append(metrics)

            print(
                f"threshold={threshold:.3f} | "
                f"precision={metrics['attack_precision']:.4f} | "
                f"recall={metrics['attack_recall']:.4f} | "
                f"F1={metrics['attack_f1']:.4f} | "
                f"FPR={metrics['benign_fpr']:.4f} | "
                f"ROC-AUC={metrics['roc_auc']:.4f} | "
                f"AP={metrics['average_precision']:.4f}"
            )

    summary_path = REPORT_DIR / "cic2018_botnet_in_domain_summary.csv"
    pd.DataFrame(metric_rows).to_csv(summary_path, index=False)

    print("\nSaved predictions:", prediction_path)
    print("Saved metrics:", summary_path)
    print("\nDiagnostic experiment completed.", flush=True)


if __name__ == "__main__":
    main()
