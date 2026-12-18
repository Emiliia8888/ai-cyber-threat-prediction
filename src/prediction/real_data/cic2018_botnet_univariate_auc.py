import pandas as pd
from pathlib import Path
from sklearn.model_selection import train_test_split
from sklearn.metrics import roc_auc_score

path = (
    Path.home()
    / "Desktop/CSE-CIC-IDS2018/"
    / "Botnet-Friday-02-03-2018_TrafficForML_CICFlowMeter.parquet"
)

df = pd.read_parquet(path)
df["Label"] = df["Label"].astype(str).str.strip()
df = df[df["Label"].isin(["Benign", "Bot"])].iloc[:231476].reset_index(drop=True)

y = (df["Label"] == "Bot").astype(int)
X = df.drop(columns=["Label"])

_, X_test, _, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

features = [
    "Packet Length Min",
    "Init Bwd Win Bytes",
    "Flow Packets/s",
    "Flow Bytes/s",
    "Active Std",
    "Active Min",
    "SYN Flag Count",
    "RST Flag Count",
    "ECE Flag Count",
    "FIN Flag Count",
    "ACK Flag Count",
    "PSH Flag Count",
    "URG Flag Count",
]

results = []

for feature in features:
    values = pd.to_numeric(X_test[feature], errors="coerce")
    values = values.replace([float("inf"), -float("inf")], float("nan"))

    if values.nunique(dropna=True) < 2:
        print(f"{feature}: constant — skipped")
        continue

    values = values.fillna(values.median())
    auc = roc_auc_score(y_test, values)

    results.append({
        "feature": feature,
        "auc": auc,
        "direction_independent_auc": max(auc, 1 - auc),
    })

result_df = pd.DataFrame(results)
result_df = result_df.sort_values(
    "direction_independent_auc", ascending=False
)

print(result_df.to_string(index=False))
