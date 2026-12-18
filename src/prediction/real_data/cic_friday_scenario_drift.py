import pandas as pd

from cic_clean_scenario_split import (
    TARGET,
    load_files,
    normalize_labels,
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

FRIDAY_FILES = [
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
    df = normalize_labels(load_files(files))
    return df.drop_duplicates().reset_index(drop=True)


def main():
    train = load_unique(TRAIN_FILES)
    validation = load_unique(VALIDATION_FILES)

    validation = remove_train_overlap(train, validation)

    reference = pd.concat(
        [train, validation],
        ignore_index=True,
    )

    print("\n=== REFERENCE DATA ===")
    print(f"Train rows: {len(train):,}")
    print(f"Validation rows after overlap removal: {len(validation):,}")

    print("\n=== FRIDAY SCENARIOS ===")

    for filename in FRIDAY_FILES:
        print("\n" + "#" * 100)
        print(f"SCENARIO: {filename}")
        print("#" * 100)

        scenario = load_unique([filename])
        scenario = remove_train_overlap(reference, scenario)

        scenario = clean_invalid_values(
            convert_to_binary(scenario)
        )

        print(f"Rows after overlap removal: {len(scenario):,}")
        print("Class counts:")
        print(
            scenario[TARGET]
            .map({0: "Benign", 1: "Attack"})
            .value_counts()
            .to_string()
        )

        for feature in FEATURES:
            print(f"\n--- {feature} ---")
            rows = []

            for label, class_name in [(0, "Benign"), (1, "Attack")]:
                values = pd.to_numeric(
                    scenario.loc[
                        scenario[TARGET] == label,
                        feature,
                    ],
                    errors="coerce",
                ).dropna()

                if values.empty:
                    rows.append({
                        "Class": class_name,
                        "Valid": 0,
                        "Q25": float("nan"),
                        "Median": float("nan"),
                        "Q75": float("nan"),
                    })
                    continue

                rows.append({
                    "Class": class_name,
                    "Valid": len(values),
                    "Q25": values.quantile(0.25),
                    "Median": values.median(),
                    "Q75": values.quantile(0.75),
                })

            result = pd.DataFrame(rows)

            with pd.option_context(
                "display.float_format", lambda x: f"{x:.6g}",
                "display.width", 140,
            ):
                print(result.to_string(index=False))

    print("\n=== COMPLETE ===")
    print("Diagnostic only: no model training, threshold selection, or artifact saving.")


if __name__ == "__main__":
    main()
