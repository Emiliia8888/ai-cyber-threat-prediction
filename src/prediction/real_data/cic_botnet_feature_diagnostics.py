import numpy as np
import pandas as pd

from src.prediction.real_data.cic_clean_scenario_split import (
    TRAIN_FILES,
    TEST_FILES,
    load_files,
    convert_to_binary,
)
from src.prediction.real_data.cic_preprocessing import (
    clean_invalid_values,
    split_features_and_target,
)


TOP_N = 20


def prepare_dataset(raw_df):
    """Clean a dataset and separate features from the binary target."""
    df = clean_invalid_values(convert_to_binary(raw_df))
    X, y = split_features_and_target(df)

    X = X.select_dtypes(include=[np.number]).copy()
    X = X.replace([np.inf, -np.inf], np.nan)

    y = pd.Series(np.asarray(y).reshape(-1), index=X.index)

    return X, y


def describe_group(X, mask):
    """Calculate robust statistics for one group."""
    group = X.loc[mask]

    return pd.DataFrame({
        "median": group.median(),
        "q25": group.quantile(0.25),
        "q75": group.quantile(0.75),
        "missing_pct": group.isna().mean() * 100,
    })


def compare_scenarios(train_X, train_y, scenario_X, scenario_y, name):
    print(f"\n{'=' * 80}")
    print(f"SCENARIO: {name}")
    print(f"{'=' * 80}")

    benign_mask = scenario_y == 0
    attack_mask = scenario_y == 1

    print(f"Rows: {len(scenario_y):,}")
    print(f"Normal rows: {int(benign_mask.sum()):,}")
    print(f"Attack rows: {int(attack_mask.sum()):,}")

    if attack_mask.sum() == 0 or benign_mask.sum() == 0:
        print("Cannot compare: scenario needs both classes.")
        return

    # Align columns without fitting or changing any model.
    common = [
        col for col in train_X.columns
        if col in scenario_X.columns
    ]

    train_X = train_X[common]
    scenario_X = scenario_X[common]

    train_benign = describe_group(train_X, train_y == 0)
    train_attack = describe_group(train_X, train_y == 1)

    scenario_benign = describe_group(scenario_X, benign_mask)
    scenario_attack = describe_group(scenario_X, attack_mask)

    # Use the training benign IQR as a robust scale.
    # The small floor prevents division by zero.
    train_iqr = (
        train_benign["q75"] - train_benign["q25"]
    ).abs()

    scale = train_iqr.clip(lower=1e-9)

    result = pd.DataFrame(index=common)

    result["train_benign_median"] = train_benign["median"]
    result["train_attack_median"] = train_attack["median"]
    result["scenario_benign_median"] = scenario_benign["median"]
    result["scenario_attack_median"] = scenario_attack["median"]

    result["attack_shift_vs_train"] = (
        result["scenario_attack_median"]
        - result["train_attack_median"]
    ) / scale

    result["scenario_attack_vs_benign"] = (
        result["scenario_attack_median"]
        - result["scenario_benign_median"]
    ) / scale

    result["scenario_attack_missing_pct"] = (
        scenario_attack["missing_pct"]
    )

    result = result.replace([np.inf, -np.inf], np.nan)

    print("\n--- Largest attack-feature shifts vs training attacks ---")
    print(
        result.assign(
            abs_shift=result["attack_shift_vs_train"].abs()
        )
        .sort_values("abs_shift", ascending=False)
        .drop(columns="abs_shift")
        .head(TOP_N)
        .round(4)
        .to_string()
    )

    print("\n--- Features separating this scenario's attacks from normal traffic ---")
    print(
        result.assign(
            abs_separation=result["scenario_attack_vs_benign"].abs()
        )
        .sort_values("abs_separation", ascending=False)
        .drop(columns="abs_separation")
        .head(TOP_N)
        .round(4)
        .to_string()
    )

    print("\n--- Highest missing-value rates in scenario attacks ---")
    print(
        result["scenario_attack_missing_pct"]
        .sort_values(ascending=False)
        .head(10)
        .round(3)
        .to_string()
    )


def main():
    print("Loading Monday–Thursday training data...")
    train_raw = load_files(TRAIN_FILES).drop_duplicates()

    train_X, train_y = prepare_dataset(train_raw)

    print("\nTraining dataset summary:")
    print(f"Rows: {len(train_y):,}")
    print(f"Numeric features: {train_X.shape[1]}")
    print(f"Normal rows: {int((train_y == 0).sum()):,}")
    print(f"Attack rows: {int((train_y == 1).sum()):,}")

    print("\nLoading Friday scenarios...")
    for filename in TEST_FILES:
        raw = load_files([filename]).drop_duplicates()

        # Remove exact rows already present in training,
        # matching the scenario experiment's overlap policy.
        train_hashes = set(
            pd.util.hash_pandas_object(
                train_raw,
                index=False,
            )
        )
        row_hashes = pd.util.hash_pandas_object(
            raw,
            index=False,
        )
        raw = raw.loc[~row_hashes.isin(train_hashes)].copy()

        if raw.empty:
            print(f"\n{filename}: no rows after overlap removal.")
            continue

        scenario_X, scenario_y = prepare_dataset(raw)

        compare_scenarios(
            train_X,
            train_y,
            scenario_X,
            scenario_y,
            filename,
        )


if __name__ == "__main__":
    main()
