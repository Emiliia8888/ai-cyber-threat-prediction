from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from sklearn.metrics import (
    average_precision_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import train_test_split

from src.prediction.real_data.cic_botnet_seed_stability import (
    CAP,
    CIC2018_FILE,
    CIC2017_DIR,
    DATA_SEED,
    clean_pair,
    load_2017,
    make_model,
    make_preprocessor,
    sample_per_label,
)

REPORT_DIR = Path("reports/cic_botnet_ece_controlled")
MODEL_DIR = Path("models/cic_botnet_ece_controlled")

SEEDS = [7, 21, 42, 100, 123]
THRESHOLD = 0.01
ECE_COLUMN = "ECE Flag Count"


def load_2018():
    df = pd.read_parquet(CIC2018_FILE)
    df.columns = df.columns.str.strip()
    df["Label"] = (
        df["Label"].astype(str).str.strip()
        .str.replace(r"\s+", " ", regex=True)
    )
    return df


def prepare_datasets():
    base_parts = [
        sample_per_label(load_2017(filename), seed=DATA_SEED)
        for filename in [
            "Benign-Monday-no-metadata.parquet",
            "Bruteforce-Tuesday-no-metadata.parquet",
            "DoS-Wednesday-no-metadata.parquet",
        ]
    ]

    botnet_df = load_2017("Botnet-Friday-no-metadata.parquet")
    botnet_train, botnet_holdout = train_test_split(
        botnet_df,
        test_size=0.30,
        random_state=DATA_SEED,
        stratify=botnet_df["Label"],
    )

    botnet_train = sample_per_label(botnet_train, seed=DATA_SEED)
    botnet_holdout = sample_per_label(botnet_holdout, seed=DATA_SEED)

    train = pd.concat([*base_parts, botnet_train], ignore_index=True)

    ddos = sample_per_label(
        load_2017("DDoS-Friday-no-metadata.parquet"),
        seed=DATA_SEED,
    )
    portscan = sample_per_label(
        load_2017("Portscan-Friday-no-metadata.parquet"),
        seed=DATA_SEED,
    )
    test2017 = pd.concat([botnet_holdout, ddos, portscan], ignore_index=True)
    test2018 = load_2018()

    y_train = (train["Label"] != "Benign").astype("int8").to_numpy()
    y2017 = (test2017["Label"] != "Benign").astype("int8").to_numpy()
    y2018 = (test2018["Label"] != "Benign").astype("int8").to_numpy()

    return train, test2017, test2018, y_train, y2017, y2018


def evaluate(model, prep, X, y, variant, dataset):
    probabilities = model.predict_proba(prep.transform(X))[:, 1]
    predictions = (probabilities >= THRESHOLD).astype("int8")

    return {
        "seed": model.random_state,
        "variant": variant,
        "dataset": dataset,
        "threshold": THRESHOLD,
        "roc_auc": roc_auc_score(y, probabilities),
        "average_precision": average_precision_score(y, probabilities),
        "precision": precision_score(y, predictions, zero_division=0),
        "recall": recall_score(y, predictions, zero_division=0),
        "predicted_attack_rate": float(predictions.mean()),
    }



def main():
    REPORT_DIR.mkdir(parents=True, exist_ok=True)
    MODEL_DIR.mkdir(parents=True, exist_ok=True)

    train, test2017, test2018, y_train, y2017, y2018 = prepare_datasets()

    X_train, X2017 = clean_pair(train, test2017)
    _, X2018 = clean_pair(train, test2018)

    if ECE_COLUMN not in X_train.columns:
        raise ValueError(f"Required feature not found: {ECE_COLUMN}")

    variants = {
        "baseline": "keep",
        "ece_zeroed": "zero",
        "without_ece_flag": "drop",
    }

    results = []

    print(f"Training rows: {len(X_train):,}")
    print(f"CIC-IDS2017 test rows: {len(X2017):,}")
    print(f"CIC-IDS2018 test rows: {len(X2018):,}")
    print(f"Features before ablation: {X_train.shape[1]}")
    print(f"Seeds: {SEEDS}", flush=True)

    for seed in SEEDS:
        print(f"\n{'=' * 55}\nSEED: {seed}\n{'=' * 55}", flush=True)

        for variant, mode in variants.items():
            print(f"\n=== {variant} ===", flush=True)

            A_train = X_train.copy()
            A2017 = X2017.copy()
            A2018 = X2018.copy()

            if mode == "zero":
                for frame in (A_train, A2017, A2018):
                    frame[ECE_COLUMN] = 0
            elif mode == "drop":
                for frame in (A_train, A2017, A2018):
                    frame.drop(columns=[ECE_COLUMN], inplace=True)

            prep = make_preprocessor(A_train)
            Z_train = prep.fit_transform(A_train)

            model = make_model(y_train, seed)
            model.fit(Z_train, y_train)

            print(f"Training feature count: {A_train.shape[1]}")

            for dataset, X_eval, y_eval in [
                ("CIC-IDS2017", A2017, y2017),
                ("CIC-IDS2018", A2018, y2018),
            ]:
                row = evaluate(
                    model, prep, X_eval, y_eval, variant, dataset
                )
                row["seed"] = seed
                results.append(row)

                print(
                    f"{dataset}: "
                    f"ROC-AUC={row['roc_auc']:.6f}, "
                    f"AP={row['average_precision']:.6f}, "
                    f"Precision={row['precision']:.6f}, "
                    f"Recall={row['recall']:.6f}"
                )

            joblib.dump(
                {
                    "model": model,
                    "preprocessor": prep,
                    "feature_columns": A_train.columns.tolist(),
                    "variant": variant,
                    "seed": seed,
                    "data_seed": DATA_SEED,
                    "threshold": THRESHOLD,
                },
                MODEL_DIR / f"{variant}_seed_{seed}.joblib",
            )

    all_results = pd.DataFrame(results)
    output = REPORT_DIR / "results_all_seeds.csv"
    all_results.to_csv(output, index=False)

    metrics = [
        "roc_auc",
        "average_precision",
        "precision",
        "recall",
        "predicted_attack_rate",
    ]

    summary = (
        all_results
        .groupby(["dataset", "variant"])[metrics]
        .agg(["mean", "std"])
    )

    summary_output = REPORT_DIR / "summary_all_seeds.csv"
    summary.to_csv(summary_output)

    print("\n=== ALL SEEDS: RAW RESULTS ===")
    print(all_results.to_string(index=False))
    print("\n=== MEAN ± STD ACROSS SEEDS ===")
    print(summary.to_string())
    print(f"\nSaved raw results: {output}")
    print(f"Saved summary: {summary_output}")


if __name__ == "__main__":
    main()
