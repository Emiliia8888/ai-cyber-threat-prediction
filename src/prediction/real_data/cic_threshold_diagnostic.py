from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)

report_dir = Path("reports")
data_path = report_dir / "cic_friday_predictions.npz"

if not data_path.exists():
    raise FileNotFoundError(
        f"{data_path} not found. Run cic_threshold_validation first."
    )

data = np.load(data_path)
y_true = data["y_true"].astype(int)
y_proba = data["y_proba"].astype(float)

thresholds = [0.05, 0.10, 0.15, 0.20, 0.25, 0.30, 0.40, 0.50]
rows = []

for threshold in thresholds:
    y_pred = (y_proba >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(
        y_true, y_pred, labels=[0, 1]
    ).ravel()

    rows.append({
        "threshold": threshold,
        "accuracy": accuracy_score(y_true, y_pred),
        "macro_f1": f1_score(y_true, y_pred, average="macro"),
        "attack_precision": precision_score(
            y_true, y_pred, zero_division=0
        ),
        "attack_recall": recall_score(
            y_true, y_pred, zero_division=0
        ),
        "attack_f1": f1_score(y_true, y_pred, zero_division=0),
        "pr_auc": average_precision_score(y_true, y_proba),
        "true_negatives": int(tn),
        "false_positives": int(fp),
        "false_negatives": int(fn),
        "true_positives": int(tp),
    })

result = pd.DataFrame(rows)
output = report_dir / "cic_threshold_diagnostic.csv"
result.to_csv(output, index=False)

print("\n=== FRIDAY THRESHOLD DIAGNOSTIC ===")
print(result.round(4).to_string(index=False))
print(f"\nSaved: {output}")
