import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[3]

if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import numpy as np
import pandas as pd

from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    balanced_accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline

from src.prediction.real_data.cic_clean_scenario_split import (
    DATA_DIR,
    normalize_labels,
)
from src.prediction.real_data.cic_feature_engineering import (
    add_cic_features,
)
from src.prediction.real_data.cic_preprocessing import (
    build_preprocessor,
    clean_invalid_values,
)


# ------------------------------------------------------------
# CONFIGURATION
# ------------------------------------------------------------

BF = "Web Attack Brute Force"
XSS = "Web Attack XSS"

DATA_FILE = "WebAttacks-Thursday-no-metadata.parquet"

TEST_SIZE = 0.20
RANDOM_STATE = 42

N_ESTIMATORS = 300
N_JOBS = 1

OUTPUT_DIR = Path(
    "reports/cic_bf_xss_binary_rf"
)


# ------------------------------------------------------------
# 1. LOAD DATA
# ------------------------------------------------------------

def load_bf_xss_data():

    path = DATA_DIR / DATA_FILE

    if not path.exists():
        raise FileNotFoundError(
            f"Dataset not found: {path}"
        )

    print("Loading:", path)

    df = pd.read_parquet(path)

    df = normalize_labels(df)

    df = df[
        df["Label"].isin([BF, XSS])
    ].copy()

    if df.empty:
        raise ValueError(
            "No BF/XSS rows found."
        )

    print("\n===== ORIGINAL CLASS DISTRIBUTION =====")
    print(df["Label"].value_counts())

    return df


# ------------------------------------------------------------
# 2. PREPROCESSING AND FEATURE ENGINEERING
# ------------------------------------------------------------

def prepare_data(df):

    df = clean_invalid_values(df)

    df = add_cic_features(df)

    if df.isna().all().any():
        empty_columns = df.columns[
            df.isna().all()
        ].tolist()

        raise ValueError(
            f"Completely empty columns found: {empty_columns}"
        )

    X = df.drop(columns=["Label"]).copy()

    # 0 = BF, 1 = XSS
    y = (
        df["Label"]
        .eq(XSS)
        .astype("int8")
    )

    if not np.isfinite(
        X.select_dtypes(include="number").to_numpy(
            dtype=np.float64
        )
    ).all():
        raise ValueError(
            "Infinite or invalid numeric values remain."
        )

    print("\n===== PREPARED DATA =====")
    print("Rows:", len(X))
    print("Features:", X.shape[1])
    print("BF:", int((y == 0).sum()))
    print("XSS:", int((y == 1).sum()))

    return X, y


# ------------------------------------------------------------
# 3. TRAIN / TEST SPLIT
# ------------------------------------------------------------

def split_data(X, y):

    (
        X_train,
        X_test,
        y_train,
        y_test,
    ) = train_test_split(
        X,
        y,
        test_size=TEST_SIZE,
        random_state=RANDOM_STATE,
        stratify=y,
    )

    print("\n===== TRAIN / TEST SPLIT =====")

    print("Train rows:", len(X_train))
    print("Test rows:", len(X_test))

    print("\nTrain distribution:")
    print(
        y_train.value_counts()
        .sort_index()
        .rename(index={0: BF, 1: XSS})
    )

    print("\nTest distribution:")
    print(
        y_test.value_counts()
        .sort_index()
        .rename(index={0: BF, 1: XSS})
    )

    return X_train, X_test, y_train, y_test


# ------------------------------------------------------------
# 4. BUILD MODEL
# ------------------------------------------------------------

def build_model(X_train):

    preprocessor = build_preprocessor(
        X_train,
        scale_numeric=False,
    )

    classifier = RandomForestClassifier(
        n_estimators=N_ESTIMATORS,
        max_depth=None,
        min_samples_split=2,
        min_samples_leaf=1,
        class_weight="balanced",
        random_state=RANDOM_STATE,
        n_jobs=N_JOBS,
    )

    model = Pipeline(
        steps=[
            ("preprocessor", preprocessor),
            ("classifier", classifier),
        ]
    )

    return model


# ------------------------------------------------------------
# 5. EVALUATION
# ------------------------------------------------------------

def evaluate_model(
    model,
    X_test,
    y_test,
):

    predictions = model.predict(X_test)

    probabilities = model.predict_proba(X_test)[:, 1]

    metrics = {
        "accuracy": accuracy_score(
            y_test,
            predictions,
        ),
        "balanced_accuracy": balanced_accuracy_score(
            y_test,
            predictions,
        ),
        "precision_xss": precision_score(
            y_test,
            predictions,
            zero_division=0,
        ),
        "recall_xss": recall_score(
            y_test,
            predictions,
            zero_division=0,
        ),
        "f1_xss": f1_score(
            y_test,
            predictions,
            zero_division=0,
        ),
        "roc_auc": roc_auc_score(
            y_test,
            probabilities,
        ),
        "average_precision_xss": average_precision_score(
            y_test,
            probabilities,
        ),
    }

    print("\n===== TEST METRICS =====")

    for name, value in metrics.items():
        print(f"{name}: {value:.6f}")

    print("\n===== CLASSIFICATION REPORT =====")

    print(
        classification_report(
            y_test,
            predictions,
            labels=[0, 1],
            target_names=[BF, XSS],
            zero_division=0,
            digits=4,
        )
    )

    cm = confusion_matrix(
        y_test,
        predictions,
        labels=[0, 1],
    )

    print("\n===== CONFUSION MATRIX =====")
    print("Rows = actual, columns = predicted")
    print(
        pd.DataFrame(
            cm,
            index=[f"actual_{BF}", f"actual_{XSS}"],
            columns=[f"predicted_{BF}", f"predicted_{XSS}"],
        )
    )

    return metrics, predictions, probabilities, cm


# ------------------------------------------------------------
# 6. FEATURE IMPORTANCE
# ------------------------------------------------------------

def get_feature_importance(model):

    preprocessor = model.named_steps["preprocessor"]
    classifier = model.named_steps["classifier"]

    feature_names = (
        preprocessor.get_feature_names_out()
    )

    importance = pd.DataFrame({
        "feature": feature_names,
        "importance": classifier.feature_importances_,
    })

    importance = importance.sort_values(
        "importance",
        ascending=False,
    ).reset_index(drop=True)

    return importance


# ------------------------------------------------------------
# 7. SAVE RESULTS
# ------------------------------------------------------------

def save_results(
    metrics,
    y_test,
    predictions,
    probabilities,
    cm,
    importance,
):

    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    metrics_df = pd.DataFrame([
        {
            "model": "RandomForest",
            "test_size": TEST_SIZE,
            "random_state": RANDOM_STATE,
            "n_estimators": N_ESTIMATORS,
            "train_test_protocol": "stratified_random_split",
            **metrics,
        }
    ])

    metrics_df.to_csv(
        OUTPUT_DIR / "test_metrics.csv",
        index=False,
    )

    predictions_df = pd.DataFrame({
        "actual_label": np.where(
            y_test.to_numpy() == 0,
            BF,
            XSS,
        ),
        "predicted_label": np.where(
            predictions == 0,
            BF,
            XSS,
        ),
        "actual_binary": y_test.to_numpy(),
        "predicted_binary": predictions,
        "probability_bf": 1.0 - probabilities,
        "probability_xss": probabilities,
    })

    predictions_df.to_csv(
        OUTPUT_DIR / "test_predictions.csv",
        index=False,
    )

    confusion_df = pd.DataFrame(
        cm,
        index=[BF, XSS],
        columns=[BF, XSS],
    )

    confusion_df.to_csv(
        OUTPUT_DIR / "confusion_matrix.csv"
    )

    importance.to_csv(
        OUTPUT_DIR / "feature_importance.csv",
        index=False,
    )

    print("\n===== SAVED FILES =====")

    for path in sorted(OUTPUT_DIR.iterdir()):
        print(path)


# ------------------------------------------------------------
# MAIN
# ------------------------------------------------------------

def main():

    print("=" * 65)
    print("CIC-IDS2017: BINARY BF vs XSS RANDOM FOREST")
    print("=" * 65)

    df = load_bf_xss_data()

    X, y = prepare_data(df)

    (
        X_train,
        X_test,
        y_train,
        y_test,
    ) = split_data(X, y)

    del df, X, y

    model = build_model(X_train)

    print("\n===== TRAINING RANDOM FOREST =====")

    model.fit(
        X_train,
        y_train,
    )

    print("Training completed.")

    (
        metrics,
        predictions,
        probabilities,
        cm,
    ) = evaluate_model(
        model,
        X_test,
        y_test,
    )

    importance = get_feature_importance(
        model
    )

    print("\n===== TOP 20 FEATURES =====")
    print(
        importance.head(20).to_string(
            index=False
        )
    )

    save_results(
        metrics,
        y_test,
        predictions,
        probabilities,
        cm,
        importance,
    )

    print("\n===== EXPERIMENT COMPLETED =====")


if __name__ == "__main__":
    main()
