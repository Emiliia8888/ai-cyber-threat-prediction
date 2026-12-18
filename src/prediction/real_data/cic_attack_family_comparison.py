from collections import Counter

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


def print_label_counts(title, df):
    print(f"\n=== {title} ===")
    counts = df[TARGET].value_counts(dropna=False)
    print(counts.to_string())
    print(f"Total rows: {len(df):,}")


def main():
    print("Loading training data...")
    train = normalize_labels(load_files(TRAIN_FILES))
    train = train.drop_duplicates().copy()

    print_label_counts("MONDAY–THURSDAY: ORIGINAL ATTACK FAMILIES", train)

    feature_columns = [c for c in train.columns if c != TARGET]
    train_hashes = set(
        pd.util.hash_pandas_object(train[feature_columns], index=False)
    )

    print("\n=== FRIDAY: PER-SCENARIO LABEL COUNTS ===")
    scenario_frames = []

    for filename in TEST_FILES:
        print(f"\nLoading scenario: {filename}")
        scenario = normalize_labels(load_files([filename]))
        scenario = scenario.drop_duplicates().copy()

        test_hashes = pd.util.hash_pandas_object(
            scenario[feature_columns], index=False
        )
        scenario = scenario.loc[~test_hashes.isin(train_hashes)].copy()

        print_label_counts(filename, scenario)
        scenario_frames.append((filename, scenario))

    print("\n=== TRAINING ATTACK FAMILIES PRESENT? ===")
    train_labels = set(train[TARGET].unique())
    for filename in TEST_FILES:
        scenario_name = filename.replace("-Friday-no-metadata.parquet", "")
        attack_name = {
            "Botnet": "Bot",
            "DDoS": "DDoS",
            "Portscan": "PortScan",
        }[scenario_name]
        print(
            f"{scenario_name}: "
            f"exact label {attack_name!r} in Mon–Thu = "
            f"{attack_name in train_labels}"
        )

    print(
        "\nNote: Friday counts are cleaned per scenario. "
        "Rows duplicated across different Friday files can appear "
        "in more than one scenario count."
    )


if __name__ == "__main__":
    main()
