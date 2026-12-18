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
        f"{name}: {len(sample):,} rows; "
        f"Benign={(sample.target == 0).sum():,}; "
        f"Infiltration={(sample.target == 1).sum():,}"
    )
    return sample


def aggregate_by_features(df, features, prefix):
    # Normalize infinities consistently. NaNs remain NaNs.
    X = df[features].replace([float("inf"), -float("inf")], float("nan"))

    work = X.copy()
    work["target"] = df["target"].to_numpy()

    grouped = (
        work.groupby(features + ["target"], dropna=False)
        .size()
        .unstack("target", fill_value=0)
        .reset_index()
    )

    # Ensure both target columns exist.
    for target in (0, 1):
        if target not in grouped.columns:
            grouped[target] = 0

    grouped = grouped.rename(columns={
        0: f"{prefix}_benign_count",
        1: f"{prefix}_infiltration_count",
    })

    return grouped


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

    print(f"\nComparing {len(features)} features directly.")

    ga = aggregate_by_features(a, features, "infil1")
    gb = aggregate_by_features(b, features, "infil2")

    # Exact merge on all feature values, not on hashes.
    merged = ga.merge(gb, on=features, how="inner")

    if merged.empty:
        print("\nNo exact feature matches found.")
        return

    merged["same_label_pairs"] = (
        merged["infil1_benign_count"] * merged["infil2_benign_count"]
        + merged["infil1_infiltration_count"]
        * merged["infil2_infiltration_count"]
    )

    merged["conflicting_label_pairs"] = (
        merged["infil1_benign_count"]
        * merged["infil2_infiltration_count"]
        + merged["infil1_infiltration_count"]
        * merged["infil2_benign_count"]
    )

    # A feature vector is conflicting if it has opposite labels
    # across the two scenarios.
    conflicts = merged.loc[
        merged["conflicting_label_pairs"] > 0
    ].copy()

    same_pairs = int(merged["same_label_pairs"].sum())
    conflict_pairs = int(merged["conflicting_label_pairs"].sum())
    total_pairs = same_pairs + conflict_pairs

    print("\n" + "=" * 65)
    print("DIRECT FEATURE-VALUE COMPARISON")
    print("=" * 65)
    print(f"Unique matching feature vectors: {len(merged):,}")
    print(f"Matching row pairs: {total_pairs:,}")
    print(f"Same-label row pairs: {same_pairs:,}")
    print(f"Conflicting-label row pairs: {conflict_pairs:,}")

    if total_pairs:
        print(
            f"Conflicting pair share: "
            f"{conflict_pairs / total_pairs:.4%}"
        )

    print(
        "\nUnique feature vectors with conflicting labels: "
        f"{len(conflicts):,}"
    )

    # Breakdown by direction.
    direction_counts = {
        "Infiltration -> Benign": int(
            (
                conflicts["infil1_infiltration_count"]
                * conflicts["infil2_benign_count"]
            ).sum()
        ),
        "Benign -> Infiltration": int(
            (
                conflicts["infil1_benign_count"]
                * conflicts["infil2_infiltration_count"]
            ).sum()
        ),
    }

    print("\nConflicting label directions:")
    for name, count in direction_counts.items():
        print(f"{name}: {count:,}")

    # Save all conflicting feature vectors and their counts.
    output_path = OUTPUT_DIR / "infiltration_exact_label_conflicts.csv"
    conflicts.sort_values(
        "conflicting_label_pairs", ascending=False
    ).to_csv(output_path, index=False)

    print(f"\nConflict details saved: {output_path}")

    # Save a compact summary.
    summary = pd.DataFrame([
        {"metric": "unique_matching_feature_vectors", "value": len(merged)},
        {"metric": "matching_row_pairs", "value": total_pairs},
        {"metric": "same_label_pairs", "value": same_pairs},
        {"metric": "conflicting_label_pairs", "value": conflict_pairs},
        {
            "metric": "conflicting_pair_share",
            "value": conflict_pairs / total_pairs if total_pairs else 0,
        },
        {
            "metric": "unique_conflicting_feature_vectors",
            "value": len(conflicts),
        },
        {
            "metric": "infiltration_to_benign_pairs",
            "value": direction_counts["Infiltration -> Benign"],
        },
        {
            "metric": "benign_to_infiltration_pairs",
            "value": direction_counts["Benign -> Infiltration"],
        },
    ])

    summary_path = OUTPUT_DIR / "infiltration_exact_label_conflicts_summary.csv"
    summary.to_csv(summary_path, index=False)
    print(f"Summary saved: {summary_path}")


if __name__ == "__main__":
    main()
