from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import (
    roc_auc_score,
    average_precision_score,
    precision_score,
    recall_score,
    confusion_matrix,
)

INPUT = Path(
    "reports/behavior_relabeling_v2/"
    "ddos_unseen_infiltration_udp_predictions.csv"
)
OUT = Path("reports/behavior_relabeling_v2")
df = pd.read_csv(INPUT)

required = {
    "target", "attack_probability", "prediction", "role", "scenario"
}
missing = required - set(df.columns)
if missing:
    raise ValueError(f"Missing columns: {sorted(missing)}")

df["attack_probability"] = pd.to_numeric(
    df["attack_probability"], errors="coerce"
)
df["target"] = pd.to_numeric(df["target"], errors="coerce")
df = df.dropna(
    subset=["target", "attack_probability", "prediction", "role"]
).copy()

def evaluate(name, part):
    y = part["target"].astype(int)
    scores = part["attack_probability"].astype(float)
    pred = part["prediction"].astype(int)

    if y.nunique() < 2:
        return {
            "group": name,
            "n": len(part),
            "positive": int(y.sum()),
            "negative": int((y == 0).sum()),
            "roc_auc": np.nan,
            "pr_auc": np.nan,
            "precision_at_0.5": np.nan,
            "recall_at_0.5": np.nan,
            "fpr_at_0.5": np.nan,
            "mean_positive_score": scores[y == 1].mean(),
            "mean_negative_score": np.nan,
        }

    tn, fp, fn, tp = confusion_matrix(
        y, pred, labels=[0, 1]
    ).ravel()

    return {
        "group": name,
        "n": len(part),
        "positive": int((y == 1).sum()),
        "negative": int((y == 0).sum()),
        "roc_auc": roc_auc_score(y, scores),
        "pr_auc": average_precision_score(y, scores),
        "precision_at_0.5": precision_score(
            y, pred, zero_division=0
        ),
        "recall_at_0.5": recall_score(
            y, pred, zero_division=0
        ),
        "fpr_at_0.5": fp / (fp + tn) if fp + tn else np.nan,
        "mean_positive_score": scores[y == 1].mean(),
        "mean_negative_score": scores[y == 0].mean(),
    }

# Загальні метрики для Infil1 та Infil2 окремо.
results = []

for scenario in ["Infil1", "Infil2"]:
    part = df[
        (df["scenario"] == scenario)
        & (df["role"].isin([
            "Unseen_Infiltration_UDP",
            "Infiltration_Benign_UDP_Control",
        ]))
    ]
    if not part.empty:
        results.append(evaluate(
            f"{scenario}: Infiltration vs Benign UDP", part
        ))

# Об'єднаний результат двох Infiltration сценаріїв.
part = df[
    df["role"].isin([
        "Unseen_Infiltration_UDP",
        "Infiltration_Benign_UDP_Control",
    ])
]
if not part.empty:
    results.append(evaluate(
        "Combined: Infiltration vs Benign UDP", part
    ))

# Відомий LOIC-UDP проти DDoS2 Benign — контроль.
part = df[
    df["role"].isin([
        "Known_LOIC_UDP",
        "DDoS2_Benign_Control",
    ])
]
if not part.empty:
    results.append(evaluate(
        "Control: LOIC-UDP vs DDoS2 Benign UDP", part
    ))

metrics = pd.DataFrame(results)
metrics.to_csv(OUT / "infiltration_udp_score_metrics.csv", index=False)

# Розподіл attack_probability за ролями.
distribution = (
    df.groupby(["scenario", "role"])["attack_probability"]
    .agg(
        count="count",
        mean="mean",
        std="std",
        min="min",
        p01=lambda x: x.quantile(0.01),
        p05=lambda x: x.quantile(0.05),
        median="median",
        p95=lambda x: x.quantile(0.95),
        p99=lambda x: x.quantile(0.99),
        max="max",
    )
    .reset_index()
)
distribution.to_csv(
    OUT / "infiltration_udp_score_distribution.csv", index=False
)

print("\n=== CLASSIFICATION / RANKING METRICS ===")
print(metrics.to_string(index=False))

print("\n=== ATTACK PROBABILITY DISTRIBUTION ===")
print(distribution.to_string(index=False))

print("\nSaved:")
print(OUT / "infiltration_udp_score_metrics.csv")
print(OUT / "infiltration_udp_score_distribution.csv")
