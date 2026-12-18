
import json
from pathlib import Path

import numpy as np
import pandas as pd

from src.prediction.real_data.cic_clean_scenario_split import (
    DATA_DIR,
    TARGET,
    TRAIN_FILES,
    TEST_FILES,
    load_files,
    normalize_labels,
    remove_train_overlap,
)

REPORT_PATH = Path(
    "reports/cic_attack_distribution_diagnostics.json"
)

FEATURES = [
    "Bwd Packet Length Std",
    "Packet Length Std",
    "Packet Length Variance",
    "Bwd Packet Length Mean",
    "Bwd Packet Length Max",
    "Packet Length Mean",
    "Packet Length Max",
    "Flow IAT Mean",
    "Flow IAT Max",
    "Fwd IAT Mean",
    "Fwd IAT Max",
    "Flow Duration",
    "Flow Packets/s",
    "Flow Bytes/s",
    "Total Fwd Packets",
    "Total Backward Packets",
    "Init Fwd Win Bytes",
    "Init Bwd Win Bytes",
]


def describe_group(df, feature_columns):
    result = {}

    for feature in feature_columns:
        values = pd.to_numeric(
            df[feature], errors="coerce"
        ).replace([np.inf, -np.inf], np.nan).dropna()

        if values.empty:
            result[feature] = {
                "count": 0,
                "mean": None,
                "median": None,
                "zero_pct": None,
                "p90": None,
            }
            continue

        result[feature] = {
            "count": int(len(values)),
            "mean": float(values.mean()),
            "median": float(values.median()),
            "zero_pct": float(values.eq(0).mean() * 100),
            "p90": float(values.quantile(0.90)),
        }

    return result


def main():
    print("Loading training scenarios...")
    train = normalize_labels(
        load_files(TRAIN_FILES)
    ).drop_duplicates().copy()

    print("\nLoading Friday scenarios separately...")
    scenario_frames = {}

    for filename in TEST_FILES:
        frame = normalize_labels(
            load_files([filename])
        ).drop_duplicates().copy()

        # Keep each scenario separate and preserve its original labels.
        scenario_name = filename.split("-Friday")[0]
        scenario_frames[scenario_name] = frame

    # Apply the benchmark's train-overlap rule to Friday data.
    friday = pd.concat(
        list(scenario_frames.values()),
        ignore_index=True,
    )
    friday = remove_train_overlap(train, friday)

    # Identify which Friday rows survived overlap removal.
    # Reconstruct scenario groups from the combined cleaned set by
    # feature hashes, retaining the original scenario labels.
    feature_columns = [
        col for col in train.columns if col != TARGET
    ]

    friday_hashes = pd.util.hash_pandas_object(
        friday[feature_columns], index=False
    )

    clean_scenarios = {}
    for name, frame in scenario_frames.items():
        hashes = pd.util.hash_pandas_object(
            frame[feature_columns], index=False
        )
        clean_scenarios[name] = frame.loc[
            hashes.isin(set(friday_hashes))
        ].copy()

    # Training attacks are all non-Benign labels from Monday–Thursday.
    train_attacks = train.loc[
        train[TARGET].ne("Benign")
    ].copy()

    required = [
        col for col in FEATURES
        if col in train.columns
    ]

    missing_from_train = sorted(set(FEATURES) - set(train.columns))
    if missing_from_train:
        print("Features unavailable in train:", missing_from_train)

    report = {
        "data_dir": str(DATA_DIR),
        "training_attack_rows": int(len(train_attacks)),
        "training_attack_labels": {
            str(k): int(v)
            for k, v in train_attacks[TARGET].value_counts().items()
        },
        "features": required,
        "scenarios": {},
    }

    groups = {
        "Training attacks (Mon-Thu)": train_attacks
    }

    for name, frame in clean_scenarios.items():
        attack_rows = frame.loc[
            frame[TARGET].ne("Benign")
        ].copy()

        groups[f"{name} attacks"] = attack_rows

        report["scenarios"][name] = {
            "rows_after_overlap_removal": int(len(frame)),
            "attack_rows": int(len(attack_rows)),
            "attack_labels": {
                str(k): int(v)
                for k, v in attack_rows[TARGET]
                .value_counts().items()
            },
            "attack_feature_stats": describe_group(
                attack_rows, required
            ),
        }

    report["training_attack_feature_stats"] = describe_group(
        train_attacks, required
    )

    REPORT_PATH.parent.mkdir(parents=True, exist_ok=True)
    REPORT_PATH.write_text(
        json.dumps(report, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )

    print("\n=== ATTACK-ONLY COUNTS ===")
    for name, frame in groups.items():
        print(f"{name}: {len(frame):,} rows")

    print(f"\nSaved report: {REPORT_PATH}")


if __name__ == "__main__":
    main()
