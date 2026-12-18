import numpy as np
import pandas as pd

from cic_clean_scenario_split import (
    DATA_DIR,
    TARGET,
    normalize_labels,
    load_files,
    remove_train_overlap,
    convert_to_binary,
)
from cic_preprocessing import clean_invalid_values


TRAIN_FILES = [
    "Benign-Monday-no-metadata.parquet",
    "Bruteforce-Tuesday-no-metadata.parquet",
    "DoS-Wednesday-no-metadata.parquet",
]

VALIDATION_FILES = [
    "Infiltration-Thursday-no-metadata.parquet",
    "WebAttacks-Thursday-no-metadata.parquet",
]

TEST_FILES = [
    "Botnet-Friday-no-metadata.parquet",
    "DDoS-Friday-no-metadata.parquet",
    "Portscan-Friday-no-metadata.parquet",
]

FEATURES = [
    "Packet Length Variance",
    "Bwd Packet Length Std",
    "Bwd Packet Length Mean",
    "Fwd IAT Mean",
    "Flow Packets/s",
]


def load_unique(files):
    df = load_files(files)
    df = normalize_labels(df)
    return df.drop_duplicates().reset_index(drop=True)


def main():
    print("Loading scenario datasets...")

    train = load_unique(TRAIN_FILES)
    validation = load_unique(VALIDATION_FILES)
    test = load_unique(TEST_FILES)

    print("\n=== ROW COUNTS BEFORE OVERLAP REMOVAL ===")
    print(f"Train (Mon-Wed): {len(train):,}")
    print(f"Validation (Thu): {len(validation):,}")
    print(f"Test (Fri): {len(test):,}")

    validation = remove_train_overlap(train, validation)

    # Exclude rows overlapping either training or validation data.
    reference = pd.concat(
        [train, validation],
        ignore_index=True,
    )
    test = remove_train_overlap(reference, test)

    datasets = {
        "TRAIN Mon-Wed": train,
        "VALIDATION Thu": validation,
        "TEST Fri": test,
    }

    print("\n=== ROW COUNTS AFTER OVERLAP REMOVAL ===")
    for name, df in datasets.items():
        print(f"{name}: {len(df):,}")

    prepared = {}
    for name, df in datasets.items():
        binary = convert_to_binary(df)
        binary = clean_invalid_values(binary)
        prepared[name] = binary

    available = set(train.columns)
    missing = [feature for feature in FEATURES if feature not in available]
    if missing:
        raise KeyError(f"Features not found in dataset: {missing}")

    for feature in FEATURES:
        print("\n" + "=" * 90)
        print(f"FEATURE: {feature}")
        print("=" * 90)

        rows = []

        for dataset_name, df in prepared.items():
            for label, class_name in [(0, "Benign"), (1, "Attack")]:
                values = pd.to_numeric(
                    df.loc[df[TARGET] == label, feature],
                    errors="coerce",
                ).replace([np.inf, -np.inf], np.nan)

                valid = values.dropna()

                if len(valid):
                    q25 = valid.quantile(0.25)
                    median = valid.median()
                    q75 = valid.quantile(0.75)
                    mean = valid.mean()
                else:
                    q25 = median = q75 = mean = np.nan

                rows.append({
                    "Dataset": dataset_name,
                    "Class": class_name,
                    "Rows": len(values),
                    "Valid": len(valid),
                    "Missing_%": round(
                        100 * values.isna().mean(), 3
                    ) if len(values) else np.nan,
                    "Q25": q25,
                    "Median": median,
                    "Q75": q75,
                    "Mean": mean,
                })

        result = pd.DataFrame(rows)

        with pd.option_context(
            "display.max_columns", None,
            "display.width", 220,
            "display.max_colwidth", 24,
            "display.float_format", lambda x: f"{x:.6g}",
        ):
            print(result.to_string(index=False))

    print("\n=== DIAGNOSTIC COMPLETE ===")
    print("No model was trained or saved.")
    print("No threshold was selected or changed.")
    print("Friday labels were used only to separate Benign and Attack rows.")


if __name__ == "__main__":
    main()
