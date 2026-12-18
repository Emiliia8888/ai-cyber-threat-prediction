from pathlib import Path
import numpy as np
import pandas as pd

from xgboost import XGBClassifier
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder
from sklearn.metrics import average_precision_score, roc_auc_score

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
                group.sample(n=min(len(group), CAP), random_state=SEED)
            )
        frames.append(pd.concat(sampled, ignore_index=True))
    return pd.concat(frames, ignore_index=True)


def clean_features(train, other):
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

    return X_train, X_other


def main():
    train = load_group(FILES["train"])
    test = load_group(FILES["test"])

    y_train = (train["Label"] != "Benign").astype("int8")
    y_test = (test["Label"] != "Benign").astype("int8")

    X_train_df, X_test_df = clean_features(train, test)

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

    print("\nTraining the same binary XGBoost configuration...", flush=True)
    model.fit(X_train, y_train)
    probabilities = model.predict_proba(X_test)[:, 1]

    REPORT_DIR.mkdir(parents=True, exist_ok=True)

    # Importance of the transformed features, including any one-hot columns.
    try:
        feature_names = prep.get_feature_names_out()
    except Exception:
        feature_names = np.array(
            [f"feature_{i}" for i in range(len(model.feature_importances_))]
        )

    importance = pd.DataFrame({
        "feature": feature_names,
        "importance": model.feature_importances_,
    }).sort_values("importance", ascending=False)

    importance.to_csv(
        REPORT_DIR / "cic_botnet_feature_importance.csv", index=False
    )

    # Compare each Friday attack family with the model's predicted probabilities.
    rows = []
    labels = test["Label"].astype(str).to_numpy()
    for label in sorted(np.unique(labels)):
        mask = labels == label
        p = probabilities[mask]
        rows.append({
            "label": label,
            "n": int(mask.sum()),
            "mean_probability": float(np.mean(p)),
            "median_probability": float(np.median(p)),
            "p90_probability": float(np.quantile(p, 0.90)),
            "p99_probability": float(np.quantile(p, 0.99)),
            "detected_at_0.05_pct": float(np.mean(p >= 0.05) * 100),
            "detected_at_0.20_pct": float(np.mean(p >= 0.20) * 100),
        })

    family_report = pd.DataFrame(rows)
    family_report.to_csv(
        REPORT_DIR / "cic_botnet_probability_diagnostics.csv", index=False
    )

    print("\n=== TOP 20 FEATURES ===")
    print(importance.head(20).to_string(index=False))

    print("\n=== FRIDAY PROBABILITY BY LABEL ===")
    print(family_report.to_string(index=False))

    print("\n=== OVERALL FRIDAY METRICS ===")
    print("Average precision:", round(average_precision_score(y_test, probabilities), 6))
    print("ROC-AUC:", round(roc_auc_score(y_test, probabilities), 6))

    print("\nSaved reports:")
    print("reports/cic_botnet_feature_importance.csv")
    print("reports/cic_botnet_probability_diagnostics.csv")


if __name__ == "__main__":
    main()
