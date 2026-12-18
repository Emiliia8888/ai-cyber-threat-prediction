from pathlib import Path
import sys

import numpy as np
import pandas as pd

from sklearn.base import clone
from sklearn.impute import SimpleImputer
from sklearn.model_selection import train_test_split

sys.path.insert(
    0,
    str(Path(__file__).resolve().parent),
)

from evaluate_tcp_sampling_stability import (
    SAMPLE_SEEDS,
    FILES,
    load_tcp_sample,
)

from compare_infiltration_feature_engineering import build_models

from analyze_infiltration_fp_control_correlations import (
    VARIANTS,
    DIRECTION,
    remove_exact_overlaps,
    filter_labels,
    get_attack_probability,
)


ROOT = Path(__file__).resolve().parents[3]

OUTPUT_DIR = (
    ROOT
    / "reports"
    / "behavior_relabeling_v2"
    / "threshold_distribution_analysis"
)

FEATURES = [
    "Down/Up Ratio",
    "ECE Flag Count",
    "RST Flag Count",
    "Flow IAT Min",
    "Fwd IAT Min",
    "Bwd Packet Length Max",
    "Packet Length Max",
    "Packet Length Std",
    "Bwd Packets/s",
    "Flow Packets/s",
    "Fwd IAT Max",
    "Fwd IAT Total",
    "Bwd IAT Min",
    "Bwd IAT Max",
    "Bwd IAT Total",
    "Flow Bytes/s",
]


def summarize(X, mask, seed, variant, group):
    rows = []
    selected = X.loc[mask]

    for feature in FEATURES:
        if feature not in selected.columns:
            continue

        values = (
            pd.to_numeric(
                selected[feature],
                errors="coerce",
            )
            .replace([np.inf, -np.inf], np.nan)
            .dropna()
        )

        if len(values) == 0:
            continue

        rows.append({
            "seed": seed,
            "variant": variant,
            "group": group,
            "feature": feature,
            "n": len(values),
            "median": values.median(),
            "q25": values.quantile(0.25),
            "q75": values.quantile(0.75),
            "mean": values.mean(),
            "std": values.std(),
        })

    return rows


def main():
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    source_name, target_name = DIRECTION

    model_template = build_models()["XGBoost"]

    all_rows = []

    for seed in SAMPLE_SEEDS:
        print(f"\nSeed: {seed}")

        X_source, y_source = load_tcp_sample(
            FILES[source_name], seed
        )

        X_target, y_target = load_tcp_sample(
            FILES[target_name], seed
        )

        (
            X_source,
            X_target,
            overlap_count,
            source_keep_mask,
            target_keep_mask,
        ) = remove_exact_overlaps(
            X_source,
            X_target,
        )

        y_source = filter_labels(
            y_source,
            source_keep_mask,
        )

        y_target = filter_labels(
            y_target,
            target_keep_mask,
        )

        X_train, _, y_train, _ = train_test_split(
            X_source,
            y_source,
            test_size=0.20,
            random_state=42,
            stratify=y_source,
        )

        imputer = SimpleImputer(strategy="median")

        X_train_imp = pd.DataFrame(
            imputer.fit_transform(X_train),
            columns=X_train.columns,
            index=X_train.index,
        )

        X_target_imp = pd.DataFrame(
            imputer.transform(X_target),
            columns=X_target.columns,
            index=X_target.index,
        )

        benign = np.asarray(y_target) == 0

        for variant in VARIANTS:
            if variant == "baseline_all_76":
                features = list(X_train.columns)
            elif variant == "without_flow_iat_min":
                features = [
                    c for c in X_train.columns
                    if c != "Flow IAT Min"
                ]
            else:
                raise ValueError(variant)

            model = clone(model_template)

            model.fit(
                X_train_imp[features],
                y_train,
            )

            scores = get_attack_probability(
                model,
                X_target_imp[features],
            )

            masks = {
                "retained_below_030": (
                    benign & (scores < 0.30)
                ),
                "removed_030_to_050": (
                    benign
                    & (scores >= 0.30)
                    & (scores < 0.50)
                ),
                "original_below_050": (
                    benign & (scores < 0.50)
                ),
            }

            print(f"  {variant}")

            for group, mask in masks.items():
                print(f"    {group}: {mask.sum()}")

                all_rows.extend(
                    summarize(
                        X_target,
                        mask,
                        seed,
                        variant,
                        group,
                    )
                )

    result = pd.DataFrame(all_rows)

    output = (
        OUTPUT_DIR
        / "removed_control_band_summary.csv"
    )

    result.to_csv(output, index=False)

    print("\nSaved:", output)
    print("Rows:", len(result))


if __name__ == "__main__":
    main()
