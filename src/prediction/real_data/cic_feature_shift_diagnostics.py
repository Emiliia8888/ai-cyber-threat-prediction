from pathlib import Path
import json

import numpy as np
import pandas as pd

from src.prediction.real_data.cic_clean_scenario_split import (
    load_files,
    remove_train_overlap,
    convert_to_binary,
    TRAIN_FILES,
    TEST_FILES,
)
from src.prediction.real_data.cic_preprocessing import (
    clean_invalid_values,
    split_features_and_target,
)

ROOT_DIR = Path(__file__).resolve().parents[3]
TOP_N = 20


def numeric_summary(frame):
    """Calculate basic statistics for numeric features."""
    numeric = frame.select_dtypes(include=[np.number])
    summary = pd.DataFrame(index=numeric.columns)

    summary["mean"] = numeric.mean()
    summary["std"] = numeric.std()
    summary["median"] = numeric.median()
    summary["zero_pct"] = (numeric == 0).mean() * 100
    summary["missing_pct"] = numeric.isna().mean() * 100
    summary["infinite_count"] = np.isinf(
        numeric.to_numpy(dtype=float)
    ).sum(axis=0)

    return summary


def compare_scenarios(train_X, scenario_X, scenario_name):
    """Compare numeric feature distributions between train and one scenario."""
    train_num = train_X.select_dtypes(include=[np.number])
    scenario_num = scenario_X.select_dtypes(include=[np.number])

    common = sorted(set(train_num.columns) & set(scenario_num.columns))
    train_num = train_num[common]
    scenario_num = scenario_num[common]

    train_mean = train_num.mean()
    scenario_mean = scenario_num.mean()
    train_std = train_num.std().replace(0, np.nan)

    result = pd.DataFrame(index=common)
    result["train_mean"] = train_mean
    result["scenario_mean"] = scenario_mean
    result["train_median"] = train_num.median()
    result["scenario_median"] = scenario_num.median()
    result["train_zero_pct"] = (train_num == 0).mean() * 100
    result["scenario_zero_pct"] = (scenario_num == 0).mean() * 100
    result["train_missing_pct"] = train_num.isna().mean() * 100
    result["scenario_missing_pct"] = scenario_num.isna().mean() * 100

    result["standardized_mean_difference"] = (
        (scenario_mean - train_mean) / train_std
    )
    result["abs_standardized_difference"] = (
        result["standardized_mean_difference"].abs()
    )

    result = result.replace([np.inf, -np.inf], np.nan)
    result = result.sort_values(
        "abs_standardized_difference",
        ascending=False,
        na_position="last",
    )

    print(f"\n=== {scenario_name}: TOP {TOP_N} FEATURE SHIFTS ===")
    print(
        result.head(TOP_N).round(4).to_string()
    )

    return result


def main():
    print("Loading Monday–Thursday training data...")
    train_df = load_files(TRAIN_FILES).drop_duplicates().copy()

    print("\nLoading Friday scenarios...")
    scenario_files = {
        "Botnet": [TEST_FILES[0]],
        "DDoS": [TEST_FILES[1]],
        "PortScan": [TEST_FILES[2]],
    }

    scenario_frames = {}
    for name, files in scenario_files.items():
        frame = load_files(files).drop_duplicates().copy()
        frame = remove_train_overlap(train=train_df, test=frame)
        scenario_frames[name] = frame
        print(f"{name}: {len(frame):,} rows after overlap removal")

    train_df = convert_to_binary(train_df)
    train_df = clean_invalid_values(train_df)
    train_X, train_y = split_features_and_target(train_df)

    print("\nTraining class distribution:")
    print(train_y.value_counts().sort_index().to_string())

    report = {
        "training_rows": int(len(train_X)),
        "training_class_distribution": {
            str(key): int(value)
            for key, value in train_y.value_counts().sort_index().items()
        },
        "scenarios": {},
    }

    for name, frame in scenario_frames.items():
        frame = convert_to_binary(frame)
        frame = clean_invalid_values(frame)
        scenario_X, scenario_y = split_features_and_target(frame)

        if set(train_X.columns) != set(scenario_X.columns):
            missing = sorted(set(train_X.columns) - set(scenario_X.columns))
            extra = sorted(set(scenario_X.columns) - set(train_X.columns))
            raise ValueError(
                f"{name}: feature columns differ. "
                f"Missing={missing[:10]}, extra={extra[:10]}"
            )

        scenario_X = scenario_X[train_X.columns]

        print(f"\n{name} class distribution:")
        print(scenario_y.value_counts().sort_index().to_string())

        result = compare_scenarios(train_X, scenario_X, name)

        # Save full comparison, not just the top 20.
        report["scenarios"][name] = {
            "rows": int(len(scenario_X)),
            "class_distribution": {
                str(key): int(value)
                for key, value in scenario_y.value_counts().sort_index().items()
            },
            "feature_comparison": {
                feature: {
                    key: (
                        None if pd.isna(value) else float(value)
                    )
                    for key, value in row.items()
                }
                for feature, row in result.iterrows()
            },
        }

    report_path = (
        ROOT_DIR / "reports" / "cic_feature_shift_diagnostics.json"
    )
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(
        json.dumps(report, indent=2, allow_nan=False),
        encoding="utf-8",
    )

    print(f"\nFull report saved to: {report_path}")
    print("No model artifacts were modified.")


if __name__ == "__main__":
    main()
