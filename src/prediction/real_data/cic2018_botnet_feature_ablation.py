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
OUT_DIR = Path("reports/cic2018_botnet_feature_ablation")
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

DROP_SETS = {
    "baseline": [],
    "without_RST": ["RST Flag Count"],
    "without_RST_ECE": ["RST Flag Count", "ECE Flag Count"],
    "without_top3": [
        "RST Flag Count",
        "ECE Flag Count",
        "Bwd Packets/s",
    ],
}


def make_model(X_train):
    numeric_cols = X_train.select_dtypes(include=np.number).columns.tolist()
    categorical_cols = [
        c for c in X_train.columns if c not in numeric_cols
    ]

    numeric_pipeline = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
    ])

    transformers = [
        ("numeric", numeric_pipeline, numeric_cols),
    ]

    if categorical_cols:
        categorical_pipeline = Pipeline([
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("onehot", OneHotEncoder(handle_unknown="ignore")),
        ])
        transformers.append(
            ("categorical", categorical_pipeline, categorical_cols)
        )

    preprocessor = ColumnTransformer(transformers=transformers)

    model = XGBClassifier(
        n_estimators=200,
        max_depth=6,
        learning_rate=0.1,
        subsample=0.8,
        colsample_bytree=0.8,
        objective="binary:logistic",
        eval_metric="logloss",
        scale_pos_weight=1,
        random_state=SEED,
        n_jobs=-1,
        tree_method="hist",
    )

    return Pipeline([
        ("preprocessor", preprocessor),
        ("model", model),
    ])


df = pd.read_parquet(DATA_PATH)
df = df[df["Label"].isin(["Benign", "Bot"])].reset_index(drop=True)

# Зберігаємо той самий послідовний блок, що й у попередньому експерименті.
df = df.iloc[:231476].copy().reset_index(drop=True)

y = (df["Label"] == "Bot").astype(int)
X = df.drop(columns=["Label"]).replace([np.inf, -np.inf], np.nan)

for col in NON_NEGATIVE_FEATURES:
    if col in X.columns:
        X[col] = X[col].mask(X[col] < 0, np.nan)

# Ті самі індекси train/test для всіх чотирьох моделей.
train_idx = np.arange(0, 192896)
test_idx = np.arange(192896, 231476)

y_train = y.iloc[train_idx]
y_test = y.iloc[test_idx]

results = []

for name, drop_cols in DROP_SETS.items():
    print(f"\n=== {name} ===")

    selected_cols = [c for c in X.columns if c not in drop_cols]
    X_train = X.iloc[train_idx][selected_cols]
    X_test = X.iloc[test_idx][selected_cols]

    pipeline = make_model(X_train)

    # Вага класу обчислюється лише за навчальною вибіркою.
    ratio = (y_train == 0).sum() / (y_train == 1).sum()
    pipeline.named_steps["model"].set_params(scale_pos_weight=ratio)

    pipeline.fit(X_train, y_train)
    probabilities = pipeline.predict_proba(X_test)[:, 1]
    predictions = (probabilities >= THRESHOLD).astype(int)

    tn, fp, fn, tp = confusion_matrix(
        y_test, predictions, labels=[0, 1]
    ).ravel()

    row = {
        "experiment": name,
        "dropped_features": ", ".join(drop_cols) or "none",
        "n_features": len(selected_cols),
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
results_df.to_csv(OUT_DIR / "summary.csv", index=False)

print("\n=== COMPARISON ===")
print(results_df.to_string(index=False))
print(f"\nSaved: {OUT_DIR / 'summary.csv'}")
