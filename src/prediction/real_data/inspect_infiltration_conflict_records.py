from pathlib import Path

import pandas as pd

DATA_DIR = Path.home() / "Desktop" / "CSE-CIC-IDS2018"
OUTPUT_DIR = Path("reports/behavior_relabeling_v2")
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

SAMPLE_PER_CLASS = 20_000
SEED = 42

FILES = {
    "Infil1": DATA_DIR / (
        "Infil1-Wednesday-28-02-2018_TrafficForML_CICFlowMeter.parquet"
    ),
    "Infil2": DATA_DIR / (
        "Infil2-Thursday-01-03-2018_TrafficForML_CICFlowMeter.parquet"
    ),
}


def load_sample(name, path):
    df = pd.read_parquet(path)
    df = df.loc[df["Protocol"] == 17].copy()

    labels = df["Label"].astype(str).str.strip().str.lower()
    positive = labels.isin({"infilteration", "infiltration"})
    benign = labels.eq("benign")

    df = df.loc[positive | benign].copy()
    labels = df["Label"].astype(str).str.strip().str.lower()
    df["target"] = labels.isin({"infilteration", "infiltration"}).astype("int8")
    df["scenario"] = name

    parts = []
    for target in (0, 1):
        group = df.loc[df["target"] == target]
        parts.append(
            group.sample(
                n=min(SAMPLE_PER_CLASS, len(group)),
                random_state=SEED,
            )
        )

    return pd.concat(parts, ignore_index=True)


def main():
    a = load_sample("Infil1", FILES["Infil1"])
    b = load_sample("Infil2", FILES["Infil2"])

    excluded = {
        "label", "target", "protocol", "scenario", "role", "timestamp"
    }

    common = set(a.columns) & set(b.columns)
    features = sorted(
        c for c in common
        if c.strip().lower() not in excluded
        and pd.api.types.is_numeric_dtype(a[c])
        and pd.api.types.is_numeric_dtype(b[c])
    )

    def aggregate(df, prefix):
        X = df[features].replace(
            [float("inf"), -float("inf")], float("nan")
        )
        work = X.copy()
        work["target"] = df["target"].to_numpy()

        grouped = (
            work.groupby(features + ["target"], dropna=False)
            .size()
            .unstack("target", fill_value=0)
            .reset_index()
        )

        for target in (0, 1):
            if target not in grouped.columns:
                grouped[target] = 0

        return grouped.rename(columns={
            0: f"{prefix}_benign",
            1: f"{prefix}_infiltration",
        })

    ga = aggregate(a, "a")
    gb = aggregate(b, "b")
    merged = ga.merge(gb, on=features, how="inner")

    conflicts = merged.loc[
        (
            (merged["a_benign"] > 0)
            & (merged["b_infiltration"] > 0)
        )
        |
        (
            (merged["a_infiltration"] > 0)
            & (merged["b_benign"] > 0)
        )
    ]

    if conflicts.empty:
        print("No conflicting feature vectors found.")
        return

    # Keep only the feature vectors with opposite labels.
    conflict_keys = conflicts[features].drop_duplicates()

    raw_a = a.merge(conflict_keys, on=features, how="inner")
    raw_b = b.merge(conflict_keys, on=features, how="inner")

    raw = pd.concat([raw_a, raw_b], ignore_index=True)

    output = OUTPUT_DIR / "infiltration_conflict_raw_records.csv"
    raw.to_csv(output, index=False)

    print("\nCONFLICT RECORD INSPECTION")
    print(f"Conflicting feature vectors: {len(conflict_keys):,}")
    print(f"Infil1 raw records: {len(raw_a):,}")
    print(f"Infil2 raw records: {len(raw_b):,}")
    print(f"Total raw records saved: {len(raw):,}")

    metadata = [
        c for c in raw.columns
        if c not in features and c not in {"target", "scenario"}
    ]
    print("\nNon-model metadata columns available:")
    print(metadata)

    print("\nLabel counts by scenario:")
    print(
        raw.groupby(["scenario", "Label"], dropna=False)
        .size()
        .to_string()
    )

    print(f"\nSaved: {output}")


if __name__ == "__main__":
    main()
