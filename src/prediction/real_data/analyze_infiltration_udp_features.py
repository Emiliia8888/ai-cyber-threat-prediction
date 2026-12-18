from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import ks_2samp

BASE = Path.home() / "Desktop" / "CSE-CIC-IDS2018"
OUT = Path("reports/behavior_relabeling_v2")
OUT.mkdir(parents=True, exist_ok=True)

FILES = {
    "DDoS2": BASE / "DDoS2-Wednesday-21-02-2018_TrafficForML_CICFlowMeter.parquet",
    "Infil1": BASE / "Infil1-Wednesday-28-02-2018_TrafficForML_CICFlowMeter.parquet",
    "Infil2": BASE / "Infil2-Thursday-01-03-2018_TrafficForML_CICFlowMeter.parquet",
}

SEED = 42
SAMPLE_SIZE = 10_000

groups = {}

for scenario, path in FILES.items():
    print(f"\nReading {scenario}: {path.name}")
    df = pd.read_parquet(path)

    label_col = next(
        (c for c in df.columns if c.strip().lower() == "label"),
        None
    )
    protocol_col = next(
        (c for c in df.columns if c.strip().lower() == "protocol"),
        None
    )

    if label_col is None or protocol_col is None:
        raise ValueError(
            f"Could not find Label/Protocol in {path.name}. "
            f"Columns: {df.columns.tolist()}"
        )

    labels = df[label_col].astype(str).str.strip().str.lower()
    protocol = pd.to_numeric(df[protocol_col], errors="coerce")

    # Усі групи в цьому аналізі — UDP (Protocol 17).
    udp = df.loc[protocol == 17].copy()
    udp_labels = labels.loc[udp.index]

    if scenario == "DDoS2":
        masks = {
            "DDoS2_Benign_UDP": udp_labels == "benign",
            "LOIC_UDP": udp_labels == "ddos attack-loic-udp",
        }
    else:
        masks = {
            f"{scenario}_Infiltration_UDP": udp_labels == "infilteration",
            f"{scenario}_Benign_UDP": udp_labels == "benign",
        }

    for group_name, mask in masks.items():
        part = udp.loc[mask].copy()
        if part.empty:
            print(f"WARNING: {group_name} has no rows")
            continue

        groups[group_name] = part
        print(f"{group_name}: {len(part):,} rows")

# Спільні числові ознаки.
excluded = {"protocol"}
feature_sets = [
    {
        c for c in df.select_dtypes(include=np.number).columns
        if c.strip().lower() not in excluded
    }
    for df in groups.values()
]
features = sorted(set.intersection(*feature_sets))

if not features:
    raise ValueError("No common numeric features found")

print(f"\nCommon numeric features: {len(features)}")

# Відтворювана вибірка однакового розміру для кожної групи.
sampled = {}

for name, df in groups.items():
    n = min(SAMPLE_SIZE, len(df))
    sampled[name] = df[features].sample(
        n=n, random_state=SEED
    ).replace([np.inf, -np.inf], np.nan)

# 1. Описова статистика.
summary_rows = []

for name, df in sampled.items():
    for feature in features:
        values = df[feature].dropna()
        if values.empty:
            continue

        summary_rows.append({
            "group": name,
            "feature": feature,
            "count": len(values),
            "mean": values.mean(),
            "std": values.std(),
            "min": values.min(),
            "p25": values.quantile(0.25),
            "median": values.median(),
            "p75": values.quantile(0.75),
            "p95": values.quantile(0.95),
            "max": values.max(),
        })

summary = pd.DataFrame(summary_rows)
summary.to_csv(OUT / "infiltration_udp_feature_summary.csv", index=False)

# 2. Порівняння розподілів за KS statistic.
comparisons = [
    ("Infil1_Infiltration_UDP", "Infil1_Benign_UDP"),
    ("Infil2_Infiltration_UDP", "Infil2_Benign_UDP"),
    ("Infil1_Infiltration_UDP", "LOIC_UDP"),
    ("Infil2_Infiltration_UDP", "LOIC_UDP"),
    ("Infil1_Infiltration_UDP", "DDoS2_Benign_UDP"),
    ("Infil2_Infiltration_UDP", "DDoS2_Benign_UDP"),
]

comparison_rows = []

for group_a, group_b in comparisons:
    if group_a not in sampled or group_b not in sampled:
        continue

    for feature in features:
        a = sampled[group_a][feature].dropna()
        b = sampled[group_b][feature].dropna()

        if len(a) < 2 or len(b) < 2:
            continue

        result = ks_2samp(a, b)

        comparison_rows.append({
            "group_a": group_a,
            "group_b": group_b,
            "feature": feature,
            "ks_statistic": result.statistic,
            "p_value": result.pvalue,
            "median_a": a.median(),
            "median_b": b.median(),
            "mean_a": a.mean(),
            "mean_b": b.mean(),
        })

comparisons_df = pd.DataFrame(comparison_rows)
comparisons_df.to_csv(
    OUT / "infiltration_udp_feature_comparisons.csv",
    index=False
)

# 3. Топ-20 ознак для кожного порівняння.
print("\n" + "=" * 85)
print("TOP FEATURES BY KS STATISTIC")
print("=" * 85)

for group_a, group_b in comparisons:
    subset = comparisons_df[
        (comparisons_df["group_a"] == group_a)
        & (comparisons_df["group_b"] == group_b)
    ].sort_values("ks_statistic", ascending=False)

    if subset.empty:
        continue

    print(f"\n{group_a} vs {group_b}")
    print(
        subset[[
            "feature", "ks_statistic",
            "median_a", "median_b"
        ]].head(20).to_string(index=False)
    )

print("\nSaved:")
print(OUT / "infiltration_udp_feature_summary.csv")
print(OUT / "infiltration_udp_feature_comparisons.csv")
