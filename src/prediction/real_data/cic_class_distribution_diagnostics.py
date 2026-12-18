from pathlib import Path

import numpy as np
import pandas as pd

from src.prediction.real_data.cic_clean_scenario_split import (
    TRAIN_FILES,
    TEST_FILES,
    load_files,
    remove_train_overlap,
    convert_to_binary,
)
from src.prediction.real_data.cic_preprocessing import (
    clean_invalid_values,
    split_features_and_target,
)


REPORT_DIR = Path("reports")
REPORT_PATH = REPORT_DIR / "cic_class_distribution_diagnostics.json"


def prepare_binary_data(frame):
    """Process a copy of a dataframe without modifying the raw reference."""
    frame = convert_to_binary(frame.copy())
    frame = clean_invalid_values(frame)
    return frame


def get_class_counts(frame):
    """Return class counts from the processed Label column."""
    if "Label" not in frame.columns:
        raise KeyError(
            "The processed dataframe has no 'Label' column. "
            "Check convert_to_binary()."
        )

    return {
        str(label): int(count)
        for label, count in frame["Label"].value_counts(dropna=False).items()
    }


def get_normal_mask(labels):
    """Identify normal rows while supporting string or numeric labels."""
    values = pd.Series(labels).astype(str).str.strip().str.lower()
    return values.isin({"normal", "benign", "0", "0.0"})


def get_attack_mask(labels):
    """Identify attack rows while supporting string or numeric labels."""
    values = pd.Series(labels).astype(str).str.strip().str.lower()
    return values.isin({"attack", "1", "1.0"})


def scenario_name(file_path):
    """Create a readable scenario name from the source filename."""
    name = Path(str(file_path)).stem.lower()

    for keyword in ("botnet", "ddos", "portscan", "port_scan"):
        if keyword in name:
            return keyword.replace("_", "").upper()

    return Path(str(file_path)).stem


def numeric_feature_summary(train_frame, test_frame, scenario):
    """Compare scenario attack features with the training-normal baseline."""
    train_processed = prepare_binary_data(train_frame)
    test_processed = prepare_binary_data(test_frame)

    train_X, train_y = split_features_and_target(train_processed)
    test_X, test_y = split_features_and_target(test_processed)

    # Ensure feature columns match and retain the training feature order.
    feature_columns = [
        column for column in train_X.columns
        if column in test_X.columns
    ]

    train_X = train_X[feature_columns]
    test_X = test_X[feature_columns]

    train_normal = get_normal_mask(train_y)
    test_attack = get_attack_mask(test_y)

    train_normal_X = train_X.loc[train_normal]
    test_attack_X = test_X.loc[test_attack]

    results = []

    for column in feature_columns:
        train_values = pd.to_numeric(
            train_normal_X[column], errors="coerce"
        ).replace([np.inf, -np.inf], np.nan).dropna()

        attack_values = pd.to_numeric(
            test_attack_X[column], errors="coerce"
        ).replace([np.inf, -np.inf], np.nan).dropna()

        if train_values.empty or attack_values.empty:
            continue

        baseline_mean = float(train_values.mean())
        baseline_std = float(train_values.std(ddof=0))
        attack_mean = float(attack_values.mean())

        if not np.isfinite(baseline_std) or baseline_std == 0:
            standardized_difference = None
        else:
            standardized_difference = (
                attack_mean - baseline_mean
            ) / baseline_std

        results.append({
            "scenario": scenario,
            "feature": str(column),
            "train_normal_mean": baseline_mean,
            "friday_attack_mean": attack_mean,
            "train_normal_std": baseline_std,
            "standardized_difference": (
                float(standardized_difference)
                if standardized_difference is not None
                and np.isfinite(standardized_difference)
                else None
            ),
        })

    results.sort(
        key=lambda item: abs(item["standardized_difference"])
        if item["standardized_difference"] is not None
        else -1,
        reverse=True,
    )

    return results


def main():
    REPORT_DIR.mkdir(parents=True, exist_ok=True)

    print("=" * 72)
    print("CIC-IDS2017 CLASS DISTRIBUTION DIAGNOSTICS")
    print("=" * 72)

    # IMPORTANT: preserve the original labels for overlap detection.
    print("\n[1/4] Loading raw training data...")
    train_raw = load_files(TRAIN_FILES).drop_duplicates().copy()

    print(f"Raw training rows after duplicate removal: {len(train_raw):,}")
    print(f"Raw training columns: {len(train_raw.columns)}")

    # A separate processed copy is used for class statistics.
    train_processed = prepare_binary_data(train_raw)
    train_counts = get_class_counts(train_processed)

    print("\nTraining class counts:")
    for label, count in train_counts.items():
        print(f"  {label}: {count:,}")

    train_X, train_y = split_features_and_target(train_processed)
    print(f"Training feature rows: {len(train_X):,}")
    print(f"Training target rows:  {len(train_y):,}")

    if len(train_X) != len(train_y):
        raise ValueError("Training features and labels have different lengths.")

    print("\n[2/4] Processing Friday scenarios...")
    scenario_reports = []
    all_feature_shifts = []

    for file_path in TEST_FILES:
        print("\n" + "-" * 72)
        name = scenario_name(file_path)
        print(f"Scenario: {name}")
        print(f"Source: {file_path}")

        # Load and deduplicate this scenario, keeping its original labels.
        test_raw = load_files([file_path]).drop_duplicates().copy()
        rows_before_overlap = len(test_raw)

        # Always compare against the untouched raw training dataframe.
        test_raw = remove_train_overlap(
            train=train_raw,
            test=test_raw,
        )

        rows_after_overlap = len(test_raw)
        removed_overlap = rows_before_overlap - rows_after_overlap

        # Only now transform labels and clean invalid values.
        test_processed = prepare_binary_data(test_raw)
        test_counts = get_class_counts(test_processed)

        test_X, test_y = split_features_and_target(test_processed)

        print(f"Rows before overlap removal: {rows_before_overlap:,}")
        print(f"Rows after overlap removal:  {rows_after_overlap:,}")
        print(f"Rows removed as overlap:     {removed_overlap:,}")
        print(f"Rows after processing:       {len(test_processed):,}")
        print(f"Feature rows:                {len(test_X):,}")
        print(f"Target rows:                 {len(test_y):,}")
        print("Class counts:")

        for label, count in test_counts.items():
            print(f"  {label}: {count:,}")

        # These checks help identify any unexpected row-count changes.
        if len(test_X) != len(test_y):
            raise ValueError(
                f"{name}: feature and target row counts do not match."
            )

        if len(test_processed) != len(test_X):
            raise ValueError(
                f"{name}: processing unexpectedly changed the row count."
            )

        total_from_counts = sum(test_counts.values())
        if total_from_counts != len(test_processed):
            raise ValueError(
                f"{name}: class counts sum to {total_from_counts:,}, "
                f"but the dataframe contains {len(test_processed):,} rows."
            )

        normal_mask = get_normal_mask(test_y)
        attack_mask = get_attack_mask(test_y)

        scenario_report = {
            "scenario": name,
            "source_file": str(file_path),
            "rows_before_overlap_removal": int(rows_before_overlap),
            "rows_after_overlap_removal": int(rows_after_overlap),
            "rows_removed_as_overlap": int(removed_overlap),
            "rows_after_processing": int(len(test_processed)),
            "class_counts": test_counts,
            "normal_rows": int(normal_mask.sum()),
            "attack_rows": int(attack_mask.sum()),
        }

        scenario_reports.append(scenario_report)

        shifts = numeric_feature_summary(
            train_frame=train_raw,
            test_frame=test_raw,
            scenario=name,
        )
        all_feature_shifts.extend(shifts)

        print("\nLargest attack-vs-training-normal feature differences:")
        for item in shifts[:10]:
            value = item["standardized_difference"]
            display_value = (
                f"{value:+.3f}" if value is not None else "undefined"
            )
            print(
                f"  {item['feature']}: {display_value} "
                f"(training normal mean="
                f"{item['train_normal_mean']:.4f}, "
                f"Friday attack mean="
                f"{item['friday_attack_mean']:.4f})"
            )

    print("\n[3/4] Saving report...")

    report = {
        "training": {
            "rows_after_duplicate_removal": int(len(train_raw)),
            "rows_after_processing": int(len(train_processed)),
            "class_counts": train_counts,
        },
        "scenarios": scenario_reports,
        "feature_shifts": all_feature_shifts,
        "notes": [
            "Raw training labels are preserved for overlap detection.",
            "Friday overlap removal occurs before binary label conversion.",
            "Class counts are calculated after overlap removal and processing.",
            "Standardized differences compare Friday attack means with "
            "training-normal means; they are descriptive, not causal.",
        ],
    }

    REPORT_PATH.write_text(
        __import__("json").dumps(report, indent=2, allow_nan=False),
        encoding="utf-8",
    )

    print(f"Saved: {REPORT_PATH}")

    print("\n[4/4] Final row-count summary")
    print(f"Training rows: {len(train_processed):,}")

    for item in scenario_reports:
        print(
            f"{item['scenario']}: "
            f"{item['rows_before_overlap_removal']:,} before overlap, "
            f"{item['rows_after_overlap_removal']:,} after overlap, "
            f"{item['rows_removed_as_overlap']:,} removed; "
            f"{item['normal_rows']:,} normal and "
            f"{item['attack_rows']:,} attack"
        )

    print("\nDiagnostics completed. No model artifacts were changed.")


if __name__ == "__main__":
    main()
