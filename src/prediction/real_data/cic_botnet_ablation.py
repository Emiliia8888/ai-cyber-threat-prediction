from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from xgboost import XGBClassifier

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


CIC2017_DIR = Path.home() / "Desktop" / "CIC-IDS2017"
CIC2018_FILE = (
    Path.home()
    / "Desktop"
    / "CSE-CIC-IDS2018"
    / "Botnet-Friday-02-03-2018_TrafficForML_CICFlowMeter.parquet"
)

REPORT_DIR = Path("reports/cic_botnet_ablation_single_flag_tests")
MODEL_DIR = Path("models/cic_botnet_ablation_single_flag_tests")

SEED = 42
CAP = 10_000
THRESHOLDS = [0.005, 0.01, 0.5]

DROP_VARIANTS = {
    "baseline": [],
    "without_packet_length_min": [
        "Packet Length Min",
    ],
    "without_both_min_features": [
        "Packet Length Min",
        "Bwd Packet Length Min",
    ],
    "without_flags": [
        "RST Flag Count",
        "ECE Flag Count",
    ],
    "without_rst_flag": [
        "RST Flag Count",
    ],
    "without_ece_flag": [
        "ECE Flag Count",
    ],
    "without_flags_and_both_min_features": [
        "RST Flag Count",
        "ECE Flag Count",
        "Packet Length Min",
        "Bwd Packet Length Min",
    ],
}


def load_2017(filename):
    print(f"Loading CIC-IDS2017: {filename}", flush=True)
    df = pd.read_parquet(CIC2017_DIR / filename)
    df.columns = df.columns.str.strip()
    df["Label"] = (
        df["Label"].astype(str).str.strip()
        .str.replace(r"\s+", " ", regex=True)
    )
    return df


def sample_per_label(df, cap=CAP, seed=SEED):
    parts = []
    for _, group in df.groupby("Label", sort=False):
        parts.append(
            group.sample(n=min(len(group), cap), random_state=seed)
        )
    return pd.concat(parts, ignore_index=True)


def clean_pair(train_df, other_df):
    X_train = train_df.drop(columns=["Label"]).copy()
    X_other = other_df.drop(columns=["Label"]).copy()
    X_other = X_other.reindex(columns=X_train.columns)

    X_train = X_train.replace([np.inf, -np.inf], np.nan)
    X_other = X_other.replace([np.inf, -np.inf], np.nan)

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
        if col in X_train.columns:
            X_train.loc[X_train[col] < 0, col] = np.nan
            X_other.loc[X_other[col] < 0, col] = np.nan

    return X_train, X_other


def make_preprocessor(X):
    categorical = X.select_dtypes(
        include=["object", "category", "bool"]
    ).columns.tolist()
    numeric = [c for c in X.columns if c not in categorical]

    transformers = []

    if numeric:
        transformers.append((
            "numeric",
            Pipeline([
                ("imputer", SimpleImputer(strategy="median")),
            ]),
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

    return ColumnTransformer(transformers=transformers)


def make_model(y):
    positives = int((y == 1).sum())
    negatives = int((y == 0).sum())

    return XGBClassifier(
        n_estimators=200,
        max_depth=6,
        learning_rate=0.1,
        subsample=0.8,
        colsample_bytree=0.8,
        objective="binary:logistic",
        eval_metric="logloss",
        scale_pos_weight=negatives / max(positives, 1),
        random_state=SEED,
        n_jobs=-1,
        tree_method="hist",
    )


def metrics_for_split(name, variant, y_true, probabilities):
    y_true = np.asarray(y_true, dtype=np.int8)
    rows = []

    for threshold in THRESHOLDS:
        pred = (probabilities >= threshold).astype("int8")
        tn, fp, fn, tp = confusion_matrix(
            y_true, pred, labels=[0, 1]
        ).ravel()

        rows.append({
            "dataset": name,
            "variant": variant,
            "threshold": threshold,
            "rows": len(y_true),
            "accuracy": accuracy_score(y_true, pred),
            "macro_f1": f1_score(
                y_true, pred, average="macro", zero_division=0
            ),
            "attack_precision": precision_score(
                y_true, pred, zero_division=0
            ),
            "attack_recall": recall_score(
                y_true, pred, zero_division=0
            ),
            "false_positive_rate": fp / max(tn + fp, 1),
            "TN": int(tn),
            "FP": int(fp),
            "FN": int(fn),
            "TP": int(tp),
            "roc_auc": roc_auc_score(y_true, probabilities),
            "average_precision": average_precision_score(
                y_true, probabilities
            ),
        })

    return rows


def main():
    REPORT_DIR.mkdir(parents=True, exist_ok=True)
    MODEL_DIR.mkdir(parents=True, exist_ok=True)

    # Reproduce the original CIC-IDS2017 training and test split.
    base_parts = [
        sample_per_label(load_2017(filename))
        for filename in [
            "Benign-Monday-no-metadata.parquet",
            "Bruteforce-Tuesday-no-metadata.parquet",
            "DoS-Wednesday-no-metadata.parquet",
        ]
    ]
    base_train = pd.concat(base_parts, ignore_index=True)

    botnet_df = load_2017("Botnet-Friday-no-metadata.parquet")
    botnet_train, botnet_holdout = train_test_split(
        botnet_df,
        test_size=0.30,
        random_state=SEED,
        stratify=botnet_df["Label"],
    )
    botnet_train = sample_per_label(botnet_train)
    botnet_holdout = sample_per_label(botnet_holdout)

    train = pd.concat([base_train, botnet_train], ignore_index=True)

    ddos = sample_per_label(load_2017("DDoS-Friday-no-metadata.parquet"))
    portscan = sample_per_label(
        load_2017("Portscan-Friday-no-metadata.parquet")
    )
    test2017 = pd.concat(
        [botnet_holdout, ddos, portscan],
        ignore_index=True,
    )

    y_train = (train["Label"] != "Benign").astype("int8").to_numpy()
    y2017 = (test2017["Label"] != "Benign").astype("int8").to_numpy()

    # Load the independent CIC-IDS2018 Botnet-Friday capture.
    print("\nLoading CIC-IDS2018 evaluation data...", flush=True)
    test2018 = pd.read_parquet(CIC2018_FILE)
    test2018.columns = test2018.columns.str.strip()
    test2018["Label"] = (
        test2018["Label"].astype(str).str.strip()
        .str.replace(r"\s+", " ", regex=True)
    )
    y2018 = (test2018["Label"] != "Benign").astype("int8").to_numpy()

    print(f"Training rows: {len(train):,}")
    print(f"CIC-IDS2017 test rows: {len(test2017):,}")
    print(f"CIC-IDS2018 test rows: {len(test2018):,}")
    print("\nTraining label counts:")
    print(train["Label"].value_counts().to_string())
    print("\nCIC-IDS2018 label counts:")
    print(test2018["Label"].value_counts().to_string())

    results = []

    for variant, drop_columns in DROP_VARIANTS.items():
        print(f"\n{'=' * 65}")
        print(f"VARIANT: {variant}")
        print(f"Removed features: {drop_columns or 'None'}")
        print("=" * 65, flush=True)

        X_train_df, X2017_df = clean_pair(train, test2017)
        X2018_train_schema, X2018_df = clean_pair(train, test2018)

        # Remove exactly the same raw columns from every dataset.
        X_train_df = X_train_df.drop(columns=drop_columns)
        X2017_df = X2017_df.drop(columns=drop_columns)
        X2018_df = X2018_df.drop(columns=drop_columns)

        prep = make_preprocessor(X_train_df)
        X_train = prep.fit_transform(X_train_df)
        X2017 = prep.transform(X2017_df)
        X2018 = prep.transform(X2018_df)

        model = make_model(y_train)
        print("Training model...", flush=True)
        model.fit(X_train, y_train)

        p2017 = model.predict_proba(X2017)[:, 1]
        p2018 = model.predict_proba(X2018)[:, 1]

        results.extend(
            metrics_for_split("CIC-IDS2017", variant, y2017, p2017)
        )
        results.extend(
            metrics_for_split("CIC-IDS2018", variant, y2018, p2018)
        )

        artifact_path = MODEL_DIR / f"{variant}.joblib"
        joblib.dump({
            "model": model,
            "preprocessor": prep,
            "feature_columns": X_train_df.columns.tolist(),
            "removed_features": drop_columns,
            "threshold": 0.5,
            "positive_class": "Attack",
            "negative_class": "Benign",
            "seed": SEED,
        }, artifact_path)
        print(f"Saved model: {artifact_path}", flush=True)

        # Save probabilities for follow-up diagnostics.
        for dataset_name, labels, probs in [
            ("cic2017", test2017["Label"].to_numpy(), p2017),
            ("cic2018", test2018["Label"].to_numpy(), p2018),
        ]:
            pd.DataFrame({
                "actual_label": labels,
                "actual_attack": (labels != "Benign").astype("int8"),
                "attack_probability": probs,
            }).to_csv(
                REPORT_DIR / f"{variant}_{dataset_name}_predictions.csv",
                index=False,
            )

    summary = pd.DataFrame(results)
    output = REPORT_DIR / "summary.csv"
    summary.to_csv(output, index=False)

    print("\n=== RESULTS ===")
    print(
        summary[
            [
                "dataset", "variant", "threshold",
                "attack_precision", "attack_recall",
                "false_positive_rate", "macro_f1",
                "roc_auc", "average_precision",
            ]
        ].to_string(index=False)
    )
    print(f"\nFull results saved to: {output}")


if __name__ == "__main__":
    main()
