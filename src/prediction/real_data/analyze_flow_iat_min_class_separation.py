
from pathlib import Path

import numpy as np
import pandas as pd

from scipy.stats import ks_2samp
from sklearn.metrics import roc_auc_score

DATA_DIR = Path.home() / 'Desktop' / 'CSE-CIC-IDS2018'
OUTPUT_DIR = Path('reports/behavior_relabeling_v2')
FILES = {
    'Infil1': DATA_DIR / 'Infil1-Wednesday-28-02-2018_TrafficForML_CICFlowMeter.parquet',
    'Infil2': DATA_DIR / 'Infil2-Thursday-01-03-2018_TrafficForML_CICFlowMeter.parquet',
}
from evaluate_tcp_sampling_stability import SAMPLE_SEEDS, load_tcp_sample


FEATURE = "Flow IAT Min"

DETAILS_FILE = OUTPUT_DIR / "flow_iat_min_class_separation_details.csv"
SUMMARY_FILE = OUTPUT_DIR / "flow_iat_min_class_separation_summary.csv"


def main():
    existing_outputs = [
        output for output in (DETAILS_FILE, SUMMARY_FILE)
        if output.exists()
    ]
    if existing_outputs:
        raise FileExistsError(
            'Refusing to overwrite existing output files: '
            + ', '.join(str(output) for output in existing_outputs)
        )

    results = []

    for seed in SAMPLE_SEEDS:
        print(f"\nSampling seed: {seed}")

        for scenario in ["Infil1", "Infil2"]:
            X, y = load_tcp_sample(FILES[scenario], seed)

            if FEATURE not in X.columns:
                raise ValueError(
                    f'Feature {FEATURE!r} missing for scenario {scenario}.'
                )

            feature_values = pd.to_numeric(
                X[FEATURE],
                errors='coerce',
            ).replace([np.inf, -np.inf], np.nan)
            benign = feature_values.loc[y == 0].dropna()
            attack = feature_values.loc[y == 1].dropna()

            if benign.empty or attack.empty:
                raise ValueError(
                    f'Empty class after cleaning {FEATURE!r}: '
                    f'scenario={scenario}, seed={seed}, '
                    f'benign_n={len(benign)}, attack_n={len(attack)}'
                )

            # Univariate ROC-AUC: larger feature values predict attack.
            y_valid = np.concatenate([
                np.zeros(len(benign), dtype=int),
                np.ones(len(attack), dtype=int),
            ])
            scores = np.concatenate([
                benign.to_numpy(),
                attack.to_numpy(),
            ])

            auc = roc_auc_score(y_valid, scores)

            # AUC below 0.5 means the opposite direction ranks better.
            best_direction_auc = max(auc, 1 - auc)

            ks = ks_2samp(
                benign,
                attack,
                alternative="two-sided",
                method="auto",
            )

            row = {
                "sample_seed": seed,
                "scenario": scenario,
                "benign_n": len(benign),
                "attack_n": len(attack),
                "benign_median": benign.median(),
                "attack_median": attack.median(),
                "median_difference_attack_minus_benign": (
                    attack.median() - benign.median()
                ),
                "benign_zero_pct": (benign == 0).mean() * 100,
                "attack_zero_pct": (attack == 0).mean() * 100,
                "univariate_roc_auc": auc,
                "best_direction_auc": best_direction_auc,
                "ks_statistic": ks.statistic,
                "ks_pvalue": ks.pvalue,
            }

            results.append(row)

            print(
                f"{scenario}: "
                f"Benign median={row['benign_median']:.2f}, "
                f"Infiltration median={row['attack_median']:.2f}, "
                f"ROC-AUC={auc:.4f}, "
                f"best-direction AUC={best_direction_auc:.4f}, "
                f"KS={ks.statistic:.4f}"
            )

    details = pd.DataFrame(results)
    details.to_csv(DETAILS_FILE, index=False, mode='x')

    summary = (
        details
        .groupby("scenario")
        .agg(
            auc_mean=("univariate_roc_auc", "mean"),
            auc_std=("univariate_roc_auc", "std"),
            best_direction_auc_mean=("best_direction_auc", "mean"),
            median_difference_mean=(
                "median_difference_attack_minus_benign", "mean"
            ),
            ks_mean=("ks_statistic", "mean"),
            benign_zero_pct_mean=("benign_zero_pct", "mean"),
            attack_zero_pct_mean=("attack_zero_pct", "mean"),
        )
        .reset_index()
    )

    summary.to_csv(SUMMARY_FILE, index=False, mode='x')


    print("\n" + "=" * 90)
    print("CLASS SEPARATION SUMMARY")
    print("=" * 90)
    print(summary.to_string(
        index=False,
        float_format=lambda value: f"{value:.4f}",
    ))

    print("\nSaved:")
    print(DETAILS_FILE)
    print(SUMMARY_FILE)


if __name__ == "__main__":
    main()
