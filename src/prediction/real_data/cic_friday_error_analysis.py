from pathlib import Path

import numpy as np
import pandas as pd

from src.prediction.real_data.cic_clean_scenario_split import (
    load_files,
    TRAIN_FILES,
    TEST_FILES,
    normalize_labels,
)

ROOT_DIR = Path(__file__).resolve().parents[3]
PREDICTIONS_PATH = ROOT_DIR / "reports" / "cic_xgboost_friday_predictions.csv"

SCENARIO_FILES = {
    "Botnet": TEST_FILES[0],
    "DDoS": TEST_FILES[1],
    "PortScan": TEST_FILES[2],
}


def main():
    predictions = pd.read_csv(PREDICTIONS_PATH)

    print("Loading original Friday data...")
    frames = []

    for scenario, filename in SCENARIO_FILES.items():
        frame = normalize_labels(load_files([filename])).copy()
        frame["_scenario"] = scenario
        frames.append(frame)

    friday = pd.concat(frames, ignore_index=True)

    # The prediction CSV contains only scenario, label, probability and prediction.
    # Match rows using their scenario, binary label and original feature values.
    # Since no row ID was saved, this is an exploratory feature-hash analysis.
    label_col = "Label"
    feature_cols = [
        col for col in friday.columns
        if col not in {label_col, "_scenario"}
    ]

    friday["_binary_label"] = (
        friday[label_col].astype(str).str.strip().str.lower() != "benign"
    ).astype("int8")

    friday["_feature_hash"] = pd.util.hash_pandas_object(
        friday[feature_cols],
        index=False,
    ).to_numpy()

    predictions["binary_label"] = (
        predictions["true_label"] == "Attack"
    ).astype("int8")

    # The original prediction CSV does not include features or a row identifier,
    # so we cannot safely pair individual predictions to raw rows by position.
    # Instead, inspect duplicate feature groups in the raw Friday data.
    grouped = (
        friday.groupby("_feature_hash", sort=False)
        .agg(
            rows=("_binary_label", "size"),
            label_count=("_binary_label", "nunique"),
            scenarios=("_scenario", lambda s: ", ".join(sorted(set(s)))),
            labels=("_binary_label", lambda s: ", ".join(map(str, sorted(set(s))))),
        )
        .reset_index()
    )

    conflicts = grouped[grouped["label_count"] > 1]

    print(f"\nRaw Friday rows: {len(friday):,}")
    print(f"Unique feature hashes: {friday['_feature_hash'].nunique():,}")
    print(f"Feature groups with conflicting binary labels: {len(conflicts):,}")

    print("\nFirst 20 conflicting feature groups:")
    print(conflicts.head(20).to_string(index=False))

    # Show highest-probability false positives and lowest-probability attacks.
    print("\nHighest-probability benign rows predicted as attacks:")
    print(
        predictions[
            (predictions["true_label"] == "Benign")
            & (predictions["predicted_attack_at_077"] == 1)
        ]
        .sort_values("attack_probability", ascending=False)
        .groupby("scenario", group_keys=False)
        .head(5)
        .to_string(index=False)
    )

    print("\nLowest-probability true attacks:")
    print(
        predictions[predictions["true_label"] == "Attack"]
        .sort_values("attack_probability")
        .groupby("scenario", group_keys=False)
        .head(5)
        .to_string(index=False)
    )

    print(
        "\nImportant limitation: predictions CSV does not contain row IDs or "
        "features, so this script does not claim to match individual predictions "
        "to original Parquet rows."
    )


if __name__ == "__main__":
    main()
