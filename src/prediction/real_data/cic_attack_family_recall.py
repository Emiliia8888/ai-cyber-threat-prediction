from pathlib import Path

import numpy as np
import pandas as pd

path = Path("reports/cic_friday_predictions.npz")
data = np.load(path, allow_pickle=True)

y_true = data["y_true"].astype(int)
probs = data["y_proba"].astype(float)
labels = data["attack_labels"].astype(str)

if not (len(y_true) == len(probs) == len(labels)):
    raise ValueError("Prediction arrays have different lengths.")

rows = []

for label in sorted(set(labels)):
    mask = labels == label
    actual_count = int(mask.sum())

    for threshold in [0.05, 0.20]:
        predicted_attack = probs >= threshold

        rows.append({
            "true_label": label,
            "threshold": threshold,
            "samples": actual_count,
            "detected_as_attack": int(predicted_attack[mask].sum()),
            "missed_as_benign": int((~predicted_attack[mask]).sum()),
            "detection_rate": float(predicted_attack[mask].mean()),
        })

result = pd.DataFrame(rows)
result["detection_rate"] = result["detection_rate"].round(4)

output = Path("reports/cic_attack_family_recall.csv")
result.to_csv(output, index=False)

print("\n=== FRIDAY ATTACK FAMILY DETECTION ===")
print(result.to_string(index=False))
print(f"\nSaved: {output}")
