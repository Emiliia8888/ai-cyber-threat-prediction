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

SEEDS = [42, 7, 21, 123, 2026]

N_ESTIMATORS = 300
N_JOBS = 1

OUTPUT_DIR = Path(
    "reports/cic_bf_xss_binary_rf_stability"
)


# ------------------------------------------------------------
# 1. LOAD DATA
# ------------------------------------------------------------

def load_data():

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

    print("\n===== CLASS DISTRIBUTION =====")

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
            f"Completely empty columns: {empty_columns}"
        )

    X = df.drop(
        columns=["Label"]
    ).copy()

    # 0 = BF
    # 1 = XSS

    y = (
        df["Label"]
        .eq(XSS)
        .astype("int8")
    )

    numeric_values = (
        X.select_dtypes(include="number")
        .to_numpy(dtype=np.float64)
    )

    if np.isinf(numeric_values).any():

        raise ValueError(
            "Infinite numeric values remain."
        )

    print("\n===== PREPARED DATA =====")

    print("Rows:", len(X))
    print("Features:", X.shape[1])
    print("BF:", int((y == 0).sum()))
    print("XSS:", int((y == 1).sum()))

    return X, y


# ------------------------------------------------------------
# 3. BUILD MODEL
# ------------------------------------------------------------

def build_model(X_train, seed):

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
        random_state=seed,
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
# 4. RUN ONE EXPERIMENT
# ------------------------------------------------------------

def run_experiment(X, y, seed):

    print("\n" + "=" * 65)
    print(f"RANDOM STATE: {seed}")
    print("=" * 65)

    X_train, X_test, y_train, y_test = (
        train_test_split(
            X,
            y,
            test_size=TEST_SIZE,
            random_state=seed,
            stratify=y,
        )
    )

    print("\nTrain rows:", len(X_train))
    print("Test rows:", len(X_test))

    print(
        "Train BF:",
        int((y_train == 0).sum()),
    )

    print(
        "Train XSS:",
        int((y_train == 1).sum()),
    )

    print(
        "Test BF:",
        int((y_test == 0).sum()),
    )

    print(
        "Test XSS:",
        int((y_test == 1).sum()),
    )

    model = build_model(
        X_train,
        seed,
    )

    print("\nTraining Random Forest...")

    model.fit(
        X_train,
        y_train,
    )

    predictions = model.predict(
        X_test
    )

    probabilities = model.predict_proba(
        X_test
    )[:, 1]

    metrics = {
        "seed": seed,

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

    cm = confusion_matrix(
        y_test,
        predictions,
        labels=[0, 1],
    )

    tn, fp, fn, tp = cm.ravel()

    metrics.update({
        "tn": int(tn),
        "fp": int(fp),
        "fn": int(fn),
        "tp": int(tp),
    })

    print("\n===== METRICS =====")

    for name, value in metrics.items():

        if isinstance(value, (float, np.floating)):
            print(f"{name}: {value:.6f}")
        else:
            print(f"{name}: {value}")

    print("\n===== CONFUSION MATRIX =====")

    print(
        pd.DataFrame(
            cm,
            index=["Actual BF", "Actual XSS"],
            columns=["Predicted BF", "Predicted XSS"],
        )
    )

    return metrics


# ------------------------------------------------------------
# 5. MAIN
# ------------------------------------------------------------

def main():

    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    df = load_data()

    X, y = prepare_data(df)

    results = []

    for seed in SEEDS:

        metrics = run_experiment(
            X,
            y,
            seed,
        )

        results.append(metrics)

    results_df = pd.DataFrame(results)

    # --------------------------------------------------------
    # SAVE PER-SEED RESULTS
    # --------------------------------------------------------

    per_seed_path = (
        OUTPUT_DIR / "per_seed_metrics.csv"
    )

    results_df.to_csv(
        per_seed_path,
        index=False,
    )

    # --------------------------------------------------------
    # CALCULATE SUMMARY
    # --------------------------------------------------------

    metric_columns = [
        "accuracy",
        "balanced_accuracy",
        "precision_xss",
        "recall_xss",
        "f1_xss",
        "roc_auc",
        "average_precision_xss",
    ]

    summary = pd.DataFrame({
        "mean": results_df[
            metric_columns
        ].mean(),

        "std": results_df[
            metric_columns
        ].std(ddof=1),

        "min": results_df[
            metric_columns
        ].min(),

        "max": results_df[
            metric_columns
        ].max(),
    })

    summary.index.name = "metric"

    summary_path = (
        OUTPUT_DIR / "summary_metrics.csv"
    )

    summary.to_csv(
        summary_path
    )

    # --------------------------------------------------------
    # PRINT RESULTS
    # --------------------------------------------------------

    print("\n" + "=" * 65)
    print("PER-SEED RESULTS")
    print("=" * 65)

    print(
        results_df[
            ["seed"] + metric_columns
        ].to_string(index=False)
    )

    print("\n" + "=" * 65)
    print("SUMMARY: MEAN / STD / MIN / MAX")
    print("=" * 65)

    print(
        summary.to_string(
            float_format=lambda x: f"{x:.6f}"
        )
    )

    print("\n===== SAVED FILES =====")

    print(per_seed_path)
    print(summary_path)

    print("\n===== STABILITY EXPERIMENT COMPLETED =====")


if __name__ == "__main__":
    main()
