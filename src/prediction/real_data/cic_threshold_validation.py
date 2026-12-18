from pathlib import Path

import numpy as np
import pandas as pd
from xgboost import XGBClassifier
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    f1_score,
    precision_score,
    recall_score,
)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder

DATA_DIR = Path.home() / "Desktop" / "CIC-IDS2017"
REPORT_DIR = Path("reports")
SEED = 42
CAP = 10_000

FILES = {
    "train": [
        "Benign-Monday-no-metadata.parquet",
        "Bruteforce-Tuesday-no-metadata.parquet",
        "DoS-Wednesday-no-metadata.parquet",
    ],
    "validation": [
        "Infiltration-Thursday-no-metadata.parquet",
        "WebAttacks-Thursday-no-metadata.parquet",
    ],
    "test": [
        "Botnet-Friday-no-metadata.parquet",
        "DDoS-Friday-no-metadata.parquet",
        "Portscan-Friday-no-metadata.parquet",
    ],
}


def load_group(filenames):
    frames = []
    for filename in filenames:
        print(f"Loading {filename}...", flush=True)
        df = pd.read_parquet(DATA_DIR / filename)
        df.columns = df.columns.str.strip()
        df["Label"] = (
            df["Label"].astype(str).str.strip()
            .str.replace(r"\s+", " ", regex=True)
        )

        sampled = []
        for _, group in df.groupby("Label", sort=False):
            sampled.append(
                group.sample(
                    n=min(len(group), CAP),
                    random_state=SEED,
                )
            )
        result = pd.concat(sampled, ignore_index=True)
        frames.append(result)

    return pd.concat(frames, ignore_index=True)


def make_features(train, other):
    X_train = train.drop(columns=["Label"]).copy()
    X_other = other.drop(columns=["Label"]).copy()
    X_other = X_other.reindex(columns=X_train.columns)

    X_train = X_train.replace([np.inf, -np.inf], np.nan)
    X_other = X_other.replace([np.inf, -np.inf], np.nan)

    non_negative = [
        "Fwd Header Length", "Fwd Seg Size Min", "Bwd Header Length",
        "Flow Duration", "Flow Packets/s", "Flow Bytes/s", "Fwd IAT Min",
    ]
    for col in non_negative:
        if col in X_train.columns:
            X_train.loc[X_train[col] < 0, col] = np.nan
            X_other.loc[X_other[col] < 0, col] = np.nan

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
    return prep.fit_transform(X_train), prep.transform(X_other)


def main():
    train = load_group(FILES["train"])
    validation = load_group(FILES["validation"])
    test = load_group(FILES["test"])

    y_train = (train["Label"] != "Benign").astype("int8")
    y_val = (validation["Label"] != "Benign").astype("int8")
    y_test = (test["Label"] != "Benign").astype("int8")

    X_train, X_val = make_features(train, validation)
    # Transform Friday with the same preprocessing fitted on training data.
    # Recreate the preprocessing once for both validation and test below.
    X_train_df = train.drop(columns=["Label"]).copy()
    X_val_df = validation.drop(columns=["Label"]).copy()
    X_test_df = test.drop(columns=["Label"]).copy()

    X_val_df = X_val_df.reindex(columns=X_train_df.columns)
    X_test_df = X_test_df.reindex(columns=X_train_df.columns)

    # Fit one preprocessor on train and transform both holdout sets.
    X_train_df = X_train_df.replace([np.inf, -np.inf], np.nan)
    X_val_df = X_val_df.replace([np.inf, -np.inf], np.nan)
    X_test_df = X_test_df.replace([np.inf, -np.inf], np.nan)

    non_negative = [
        "Fwd Header Length", "Fwd Seg Size Min", "Bwd Header Length",
        "Flow Duration", "Flow Packets/s", "Flow Bytes/s", "Fwd IAT Min",
    ]
    for col in non_negative:
        if col in X_train_df.columns:
            X_train_df.loc[X_train_df[col] < 0, col] = np.nan
            X_val_df.loc[X_val_df[col] < 0, col] = np.nan
            X_test_df.loc[X_test_df[col] < 0, col] = np.nan

    categorical = X_train_df.select_dtypes(
        include=["object", "category", "bool"]
    ).columns.tolist()
    numeric = [c for c in X_train_df.columns if c not in categorical]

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
    X_train = prep.fit_transform(X_train_df)
    X_val = prep.transform(X_val_df)
    X_test = prep.transform(X_test_df)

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

    print("\nTraining on Monday-Wednesday...", flush=True)
    model.fit(X_train, y_train)

    val_probs = model.predict_proba(X_val)[:, 1]
    test_probs = model.predict_proba(X_test)[:, 1]
    REPORT_DIR.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        REPORT_DIR / "cic_friday_predictions.npz",
        y_true=y_test,
        y_proba=test_probs,
        attack_labels=test["Label"].astype(str).to_numpy(),
    )

    # Choose the threshold on Thursday only.
    rows = []
    for threshold in np.arange(0.05, 0.501, 0.025):
        pred = (val_probs >= threshold).astype("int8")
        rows.append({
            "threshold": round(float(threshold), 3),
            "accuracy": accuracy_score(y_val, pred),
            "macro_f1": f1_score(
                y_val, pred, average="macro", zero_division=0
            ),
            "attack_precision": precision_score(
                y_val, pred, zero_division=0
            ),
            "attack_recall": recall_score(
                y_val, pred, zero_division=0
            ),
            "attack_f1": f1_score(
                y_val, pred, zero_division=0
            ),
        })

    val_report = pd.DataFrame(rows)
    REPORT_DIR.mkdir(exist_ok=True)
    val_path = REPORT_DIR / "cic_threshold_thursday_validation.csv"
    val_report.to_csv(val_path, index=False)

    # Primary criterion: maximize Thursday Macro F1.
    best = val_report.loc[val_report["macro_f1"].idxmax()]
    chosen_threshold = float(best["threshold"])

    print("\n=== THURSDAY VALIDATION: BEST THRESHOLD ===")
    print(best.to_string())
    print("\n=== FRIDAY TEST: COMPARE THRESHOLDS ===")

    test_rows = []
    for name, threshold in [
        ("baseline_0.50", 0.5),
        ("threshold_selected_on_thursday", chosen_threshold),
    ]:
        pred = (test_probs >= threshold).astype("int8")
        row = {
            "setting": name,
            "threshold": threshold,
            "accuracy": accuracy_score(y_test, pred),
            "macro_f1": f1_score(
                y_test, pred, average="macro", zero_division=0
            ),
            "attack_precision": precision_score(
                y_test, pred, zero_division=0
            ),
            "attack_recall": recall_score(
                y_test, pred, zero_division=0
            ),
            "attack_f1": f1_score(
                y_test, pred, zero_division=0
            ),
            "pr_auc": average_precision_score(y_test, test_probs),
        }
        test_rows.append(row)
        print(pd.Series(row).to_string())
        print()

    test_report = pd.DataFrame(test_rows)
    test_path = REPORT_DIR / "cic_threshold_friday_test.csv"
    test_report.to_csv(test_path, index=False)

    print(f"Validation thresholds saved: {val_path}")
    print(f"Friday test results saved:   {test_path}")


if __name__ == "__main__":
    main()
