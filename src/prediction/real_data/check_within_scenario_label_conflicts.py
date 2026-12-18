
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
    print(f"\nLoading {name}: {path.name}")

    df = pd.read_parquet(path)

    # Keep UDP traffic only.
    df = df.loc[df["Protocol"] == 17].copy()

    labels = df["Label"].astype(str).str.strip().str.lower()

    positive = labels.isin({"infilteration", "infiltration"})
    benign = labels.eq("benign")

    df = df.loc[positive | benign].copy()

    labels = df["Label"].astype(str).str.strip().str.lower()

    df["target"] = labels.isin(
        {"infilteration", "infiltration"}
    ).astype("int8")

    parts = []

    for target in (0, 1):
        group = df.loc[df["target"] == target]

        sample_size = min(SAMPLE_PER_CLASS, len(group))

        parts.append(
            group.sample(
                n=sample_size,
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


def analyze(name, df, features):
    # Replace infinite values with NaN.
    X = df[features].replace(
        [float("inf"), -float("inf")],
        float("nan"),
    )

    work = X.copy()
    work["target"] = df["target"].to_numpy()

    # Group by exact feature values and target.
    grouped = (
        work.groupby(
            features + ["target"],
            dropna=False,
        )
        .size()
        .unstack("target", fill_value=0)
    )

    # Ensure both target columns exist.
    for target in (0, 1):
        if target not in grouped.columns:
            grouped[target] = 0

    benign = grouped[0]
    infiltration = grouped[1]

    # Feature vectors that occur with both labels.
    conflict_mask = (benign > 0) & (infiltration > 0)

    conflict_vectors = int(conflict_mask.sum())

    conflicting_rows = int(
        (
            benign[conflict_mask]
            + infiltration[conflict_mask]
        ).sum()
    )

    # Number of pairs with opposite labels.
    conflict_pairs = int(
        (
            benign[conflict_mask]
            * infiltration[conflict_mask]
        ).sum()
    )

    # Total pairs of rows sharing an exact feature vector.
    all_pairs = int(
        (benign * infiltration).sum()
        + (benign * (benign - 1) / 2).sum()
        + (infiltration * (infiltration - 1) / 2).sum()
    )

    conflicting_pair_share = (
        conflict_pairs / all_pairs
        if all_pairs
        else 0.0
    )

    result = {
        "scenario": name,
        "rows": len(df),
        "unique_feature_vectors": len(grouped),
        "conflicting_feature_vectors": conflict_vectors,
        "rows_in_conflicting_vectors": conflicting_rows,
        "conflicting_label_pairs": conflict_pairs,
        "all_same_or_opposite_label_pairs": all_pairs,
        "conflicting_pair_share": conflicting_pair_share,
    }

    print(f"\n{name} WITHIN-SCENARIO DUPLICATE CHECK")

    for key, value in result.items():
        if isinstance(value, str):
            print(f"{key:38s}: {value}")
        elif isinstance(value, float):
            print(f"{key:38s}: {value:.6f}")
        else:
            print(f"{key:38s}: {value:,}")

    return result


def main():
    samples = {
        name: load_sample(name, path)
        for name, path in FILES.items()
    }

    excluded = {
        "label",
        "target",
        "protocol",
        "scenario",
        "role",
        "timestamp",
    }

    common = (
        set(samples["Infil1"].columns)
        & set(samples["Infil2"].columns)
    )

    features = sorted(
        column
        for column in common
        if column.strip().lower() not in excluded
        and pd.api.types.is_numeric_dtype(
            samples["Infil1"][column]
        )
        and pd.api.types.is_numeric_dtype(
            samples["Infil2"][column]
        )
    )

    print(f"\nNumber of numeric model features: {len(features)}")

    results = []

    for name, df in samples.items():
        result = analyze(name, df, features)
        results.append(result)

    output = Path("reports/behavior_relabeling_v2")
    output.mkdir(parents=True, exist_ok=True)

    summary = pd.DataFrame(results)

    output_path = (
        output / "infiltration_within_scenario_conflicts.csv"
    )

    summary.to_csv(output_path, index=False)

    print("\n" + "=" * 70)
    print("SUMMARY")
    print("=" * 70)

    print(summary.to_string(index=False))

    print(f"\nSaved: {output_path}")


if __name__ == "__main__":
    main()
