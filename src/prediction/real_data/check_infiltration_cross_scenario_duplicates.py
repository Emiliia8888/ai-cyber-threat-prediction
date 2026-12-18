from pathlib import Path

import pandas as pd

DATA_DIR = Path.home() / "Desktop" / "CSE-CIC-IDS2018"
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
    df["target"] = labels.isin({"infilteration", "infiltration"}).astype(int)

    parts = []
    for target in (0, 1):
        group = df.loc[df["target"] == target]
        parts.append(
            group.sample(
                n=min(SAMPLE_PER_CLASS, len(group)),
                random_state=SEED,
            )
        )

    sample = pd.concat(parts, ignore_index=True)

    print(
        f"{name}: {len(sample):,} sampled rows; "
        f"Benign={(sample.target == 0).sum():,}; "
        f"Infiltration={(sample.target == 1).sum():,}"
    )
    return sample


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

    def make_hash_groups(df, scenario):
        X = df[features].replace([float("inf"), -float("inf")], float("nan"))
        hashes = pd.util.hash_pandas_object(X, index=False)

        result = pd.DataFrame({
            "hash": hashes.to_numpy(),
            "target": df["target"].to_numpy(),
            "scenario": scenario,
        })

        return (
            result.groupby(["hash", "target"])
            .size()
            .rename("count")
            .reset_index()
        )

    ga = make_hash_groups(a, "Infil1")
    gb = make_hash_groups(b, "Infil2")

    merged = ga.merge(gb, on="hash", suffixes=("_infil1", "_infil2"))

    if merged.empty:
        print("\nNo exact feature matches found.")
        return

    merged["label_pair"] = (
        merged["target_infil1"].map({0: "Benign", 1: "Infiltration"})
        + " -> "
        + merged["target_infil2"].map({0: "Benign", 1: "Infiltration"})
    )

    merged["matched_row_pairs"] = (
        merged["count_infil1"] * merged["count_infil2"]
    )

    print("\nExact matching feature hashes:")
    print(f"Unique matching feature vectors: {merged['hash'].nunique():,}")
    print(f"Matched row pairs: {merged['matched_row_pairs'].sum():,}")

    print("\nLabel agreement / disagreement:")
    summary = (
        merged.groupby("label_pair")
        .agg(
            unique_feature_vectors=("hash", "nunique"),
            matched_row_pairs=("matched_row_pairs", "sum"),
        )
        .sort_values("matched_row_pairs", ascending=False)
    )
    print(summary.to_string())

    same = merged[
        merged["target_infil1"] == merged["target_infil2"]
    ]["matched_row_pairs"].sum()

    different = merged[
        merged["target_infil1"] != merged["target_infil2"]
    ]["matched_row_pairs"].sum()

    total = same + different

    print("\nFINAL:")
    print(f"Same-label matched pairs: {same:,}")
    print(f"Different-label matched pairs: {different:,}")
    print(f"Different-label share: {different / total:.4%}" if total else "N/A")


if __name__ == "__main__":
    main()
