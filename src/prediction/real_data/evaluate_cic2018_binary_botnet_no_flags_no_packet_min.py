from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)

ROOT = Path.cwd()
DATA_PATH = Path(
    "/Users/emiliia/Desktop/CSE-CIC-IDS2018/"
    "Botnet-Friday-02-03-2018_TrafficForML_CICFlowMeter.parquet"
)
MODEL_PATH = ROOT / "models/cic_botnet_binary_no_flags_no_packet_min.joblib"
REPORT_DIR = ROOT / "reports/cic2018_binary_botnet_no_flags_no_packet_min"

THRESHOLD = 0.5
BENIGN_LABEL = "Benign"

# Must match the cleaning used by the training experiment.
NON_NEGATIVE_FEATURES = [
    "Fwd Header Length",
    "Fwd Seg Size Min",
    "Bwd Header Length",
    "Flow Duration",
    "Flow Packets/s",
    "Flow Bytes/s",
    "Fwd IAT Min",
]


def main():
    print("Loading saved binary model...", flush=True)
    artifact = joblib.load(MODEL_PATH)

    model = artifact["model"]
    preprocessor = artifact["preprocessor"]
    feature_columns = artifact["feature_columns"]

    print(f"Model: {type(model).__name__}")
    print(f"Saved threshold: {artifact['threshold']}")
    print(f"Raw features expected: {len(feature_columns)}")

    if float(artifact["threshold"]) != THRESHOLD:
        raise ValueError("The saved threshold is not 0.5.")

    print("\nLoading CIC-IDS2018 Botnet-Friday...", flush=True)
    df = pd.read_parquet(DATA_PATH)

    if "Label" not in df.columns:
        raise ValueError(
            f"Missing Label column. Available columns: {df.columns.tolist()}"
        )

    labels = df["Label"].astype(str).str.strip()
    print("\nActual labels:")
    print(labels.value_counts(dropna=False).to_string())

    if labels.nunique() != 2 or BENIGN_LABEL not in set(labels):
        raise ValueError(
            "Expected exactly two classes, including 'Benign'. "
            "Inspect the actual labels before continuing."
        )

    # 0 = Benign, 1 = any attack.
    y_true = (labels != BENIGN_LABEL).astype("int8").to_numpy()

    # Keep exactly the original raw training feature schema.
    X = df.drop(columns=["Label"]).copy()
    missing = sorted(set(feature_columns) - set(X.columns))
    extra = sorted(set(X.columns) - set(feature_columns))

    print(f"\nMissing expected columns: {missing}")
    print(f"Extra columns ignored: {extra}")

    if missing:
        raise ValueError(
            "CIC-IDS2018 is missing training features; refusing to evaluate."
        )

    X = X.reindex(columns=feature_columns)

    # Apply the same invalid-value treatment as the training experiment.
    X = X.replace([np.inf, -np.inf], np.nan)

    for col in NON_NEGATIVE_FEATURES:
        if col in X.columns:
            numeric = pd.to_numeric(X[col], errors="coerce")
            X.loc[numeric < 0, col] = np.nan

    print("\nRaw feature diagnostics:")
    print(f"Rows: {len(X):,}")
    print(f"Columns: {X.shape[1]}")
    print(f"Missing values: {int(X.isna().sum().sum()):,}")
    print(f"Infinite values: {int(np.isinf(X.select_dtypes(include=np.number)).sum().sum()):,}")

    print("\nApplying saved preprocessing pipeline...", flush=True)
    X_transformed = preprocessor.transform(X)
    print(f"Transformed shape: {X_transformed.shape}", flush=True)

    if X_transformed.shape[1] != model.n_features_in_:
        raise ValueError(
            f"Feature mismatch: preprocessor produced "
            f"{X_transformed.shape[1]}, model expects {model.n_features_in_}."
        )

    print("\nPredicting probabilities...", flush=True)
    probabilities = model.predict_proba(X_transformed)[:, 1]
    predictions = (probabilities >= THRESHOLD).astype("int8")

    tn, fp, fn, tp = confusion_matrix(
        y_true, predictions, labels=[0, 1]
    ).ravel()

    print("\n=== CIC-IDS2018 BINARY EVALUATION ===")
    print(f"Threshold: {THRESHOLD}")
    print(f"Rows: {len(y_true):,}")
    print(f"Accuracy: {accuracy_score(y_true, predictions):.6f}")
    print(f"Macro F1: {f1_score(y_true, predictions, average='macro'):.6f}")
    print(f"Attack precision: {precision_score(y_true, predictions, zero_division=0):.6f}")
    print(f"Attack recall: {recall_score(y_true, predictions, zero_division=0):.6f}")
    print(f"Attack F1: {f1_score(y_true, predictions, zero_division=0):.6f}")
    print(f"ROC-AUC: {roc_auc_score(y_true, probabilities):.6f}")
    print(f"Average precision: {average_precision_score(y_true, probabilities):.6f}")
    print(f"Benign false-positive rate: {fp / (fp + tn):.6f}" if (fp + tn) else "Benign FPR: undefined")
    print(f"\nTN={tn:,}  FP={fp:,}  FN={fn:,}  TP={tp:,}")

    print("\n=== CLASSIFICATION REPORT ===")
    print(
        classification_report(
            y_true,
            predictions,
            labels=[0, 1],
            target_names=["Benign", "Attack"],
            digits=4,
            zero_division=0,
        )
    )

    print("\n=== PROBABILITY DISTRIBUTION BY TRUE CLASS ===")
    for label, mask in [
        ("Benign", y_true == 0),
        ("Attack", y_true == 1),
    ]:
        p = probabilities[mask]
        print(
            f"{label}: n={len(p):,}, "
            f"mean={p.mean():.6f}, "
            f"median={np.median(p):.6f}, "
            f"p90={np.quantile(p, 0.90):.6f}, "
            f"p99={np.quantile(p, 0.99):.6f}, "
            f"predicted_attack={(p >= THRESHOLD).mean() * 100:.2f}%"
        )

    REPORT_DIR.mkdir(parents=True, exist_ok=True)

    predictions_path = REPORT_DIR / "cic2018_binary_botnet_predictions.csv"
    summary_path = REPORT_DIR / "cic2018_binary_botnet_summary.csv"

    pd.DataFrame({
        "actual_label": labels.to_numpy(),
        "actual_attack": y_true,
        "attack_probability": probabilities,
        "predicted_attack": predictions,
    }).to_csv(predictions_path, index=False)

    pd.DataFrame([{
        "dataset": "CIC-IDS2018 Botnet-Friday",
        "rows": len(y_true),
        "threshold": THRESHOLD,
        "accuracy": accuracy_score(y_true, predictions),
        "macro_f1": f1_score(y_true, predictions, average="macro"),
        "attack_precision": precision_score(y_true, predictions, zero_division=0),
        "attack_recall": recall_score(y_true, predictions, zero_division=0),
        "attack_f1": f1_score(y_true, predictions, zero_division=0),
        "roc_auc": roc_auc_score(y_true, probabilities),
        "average_precision": average_precision_score(y_true, probabilities),
        "tn": tn,
        "fp": fp,
        "fn": fn,
        "tp": tp,
    }]).to_csv(summary_path, index=False)

    print("\nSaved reports:")
    print(predictions_path)
    print(summary_path)


if __name__ == "__main__":
    main()
