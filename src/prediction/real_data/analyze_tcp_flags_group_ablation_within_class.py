from __future__ import annotations

from pathlib import Path
import warnings

import numpy as np
import pandas as pd

from sklearn.metrics import (
    average_precision_score,
    balanced_accuracy_score,
    roc_auc_score,
)
from sklearn.model_selection import StratifiedShuffleSplit

import analyze_tcp_flags_sampling_stability as sampling


# ---------------------------------------------------------
# Configuration
# ---------------------------------------------------------

base = sampling.base

OUTPUT_DIR = Path(
    "reports/behavior_relabeling_v2/"
    "tcp_flags_group_ablation_within_class"
)

SAMPLING_SEEDS = sampling.SAMPLING_SEEDS

CLASS_LABELS = {
    0: "Benign",
    1: "Infiltration",
}

METRICS = [
    "PR_AUC",
    "ROC_AUC",
    "Balanced_Accuracy",
]

ECE_RST = [
    "ECE Flag Count",
    "RST Flag Count",
]

ACK_PSH = [
    "ACK Flag Count",
    "PSH Flag Count",
]


# ---------------------------------------------------------
# Model configurations
# ---------------------------------------------------------

def get_model_features(
    control_features: list[str],
) -> dict[str, list[str]]:

    all_flags = list(base.FLAGS)

    without_ece_rst = [
        flag for flag in all_flags
        if flag not in ECE_RST
    ]

    without_ack_psh = [
        flag for flag in all_flags
        if flag not in ACK_PSH
    ]

    return {
        "Full_all_flags": (
            control_features + all_flags
        ),
        "Without_ECE_RST": (
            control_features + without_ece_rst
        ),
        "Without_ACK_PSH": (
            control_features + without_ack_psh
        ),
    }


# ---------------------------------------------------------
# Evaluation within one traffic class
# ---------------------------------------------------------

def evaluate_direction(
    source: pd.DataFrame,
    target: pd.DataFrame,
    source_name: str,
    target_name: str,
    class_label: int,
    control_features: list[str],
    sampling_seed: int,
) -> list[dict]:

    results = []

    y_source = source["target"].to_numpy(dtype=int)
    y_target = target["target"].to_numpy(dtype=int)

    if len(np.unique(y_source)) != 2:
        raise ValueError(
            f"{source_name}, class={class_label}: "
            "source must contain both target classes"
        )

    if len(np.unique(y_target)) != 2:
        raise ValueError(
            f"{target_name}, class={class_label}: "
            "target must contain both target classes"
        )

    model_features = get_model_features(
        control_features
    )

    splitter = StratifiedShuffleSplit(
        n_splits=base.N_SPLITS,
        test_size=base.TEST_SIZE,
        random_state=base.RANDOM_STATE,
    )

    for split_id, (train_idx, _) in enumerate(
        splitter.split(source, y_source),
        start=1,
    ):

        X_train_source = source.iloc[train_idx]
        y_train = y_source[train_idx]

        if len(np.unique(y_train)) != 2:
            raise ValueError(
                f"{source_name}, class={class_label}, "
                f"split={split_id}: training target has one class"
            )

        print(
            f"\n{source_name} -> {target_name} | "
            f"{CLASS_LABELS[class_label]} | "
            f"sampling seed={sampling_seed} | "
            f"split {split_id}/{base.N_SPLITS}",
            flush=True,
        )

        split_results = {}

        for model_name, features in model_features.items():

            X_train = X_train_source[features]
            X_test = target[features]

            model = base.make_model(
                base.RANDOM_STATE + split_id
            )

            # Fit preprocessing and classifier on source train only.
            model.fit(X_train, y_train)

            probabilities = model.predict_proba(X_test)[:, 1]
            predictions = (probabilities >= 0.5).astype(int)

            row = {
                "sampling_seed": sampling_seed,
                "source": source_name,
                "target": target_name,
                "class_label": class_label,
                "traffic_class": CLASS_LABELS[class_label],
                "split": split_id,
                "model": model_name,
                "n_train": len(train_idx),
                "n_test": len(target),
                "train_target_prevalence": float(y_train.mean()),
                "test_target_prevalence": float(y_target.mean()),
                "PR_AUC": average_precision_score(
                    y_target,
                    probabilities,
                ),
                "ROC_AUC": roc_auc_score(
                    y_target,
                    probabilities,
                ),
                "Balanced_Accuracy": balanced_accuracy_score(
                    y_target,
                    predictions,
                ),
            }

            results.append(row)
            split_results[model_name] = row

            print(
                f"{model_name}: "
                f"PR_AUC={row['PR_AUC']:.5f}, "
                f"ROC_AUC={row['ROC_AUC']:.5f}, "
                f"BA={row['Balanced_Accuracy']:.5f}",
                flush=True,
            )

        # Paired ablation comparisons against the full model.
        full = split_results["Full_all_flags"]

        for ablation_name in [
            "Without_ECE_RST",
            "Without_ACK_PSH",
        ]:

            ablation = split_results[ablation_name]

            delta = {
                "sampling_seed": sampling_seed,
                "source": source_name,
                "target": target_name,
                "class_label": class_label,
                "traffic_class": CLASS_LABELS[class_label],
                "split": split_id,
                "model": f"{ablation_name}_minus_Full",
                "n_train": len(train_idx),
                "n_test": len(target),
                "train_target_prevalence": float(y_train.mean()),
                "test_target_prevalence": float(y_target.mean()),
            }

            for metric in METRICS:
                delta[metric] = (
                    ablation[metric] - full[metric]
                )

            results.append(delta)

            print(
                f"{ablation_name} - Full: "
                f"PR_AUC={delta['PR_AUC']:+.5f}, "
                f"ROC_AUC={delta['ROC_AUC']:+.5f}, "
                f"BA={delta['Balanced_Accuracy']:+.5f}",
                flush=True,
            )

    return results


# ---------------------------------------------------------
# Summary construction
# ---------------------------------------------------------

def build_summaries(
    results: pd.DataFrame,
) -> tuple[pd.DataFrame, pd.DataFrame]:

    group_columns = [
        "source",
        "target",
        "class_label",
        "traffic_class",
        "sampling_seed",
        "model",
    ]

    by_seed = (
        results.groupby(group_columns)[METRICS]
        .agg(["mean", "std"])
        .reset_index()
    )

    seed_means = (
        results.groupby(group_columns)[METRICS]
        .mean()
        .reset_index()
    )

    overall = (
        seed_means.groupby(
            [
                "source",
                "target",
                "class_label",
                "traffic_class",
                "model",
            ]
        )[METRICS]
        .agg(["mean", "std", "min", "max"])
        .reset_index()
    )

    overall.columns = [
        f"{column[0]}_{column[1]}" if column[1] else column[0]
        for column in overall.columns
    ]

    delta_rows = seed_means[
        seed_means["model"].isin([
            "Without_ECE_RST_minus_Full",
            "Without_ACK_PSH_minus_Full",
        ])
    ].copy()

    stability = (
        delta_rows.groupby(
            [
                "source",
                "target",
                "class_label",
                "traffic_class",
                "model",
            ]
        )["PR_AUC"]
        .agg(
            positive_PR_AUC_seeds=lambda x: int((x > 0).sum()),
            negative_PR_AUC_seeds=lambda x: int((x < 0).sum()),
            zero_PR_AUC_seeds=lambda x: int((x == 0).sum()),
        )
        .reset_index()
    )

    overall = overall.merge(
        stability,
        on=[
            "source",
            "target",
            "class_label",
            "traffic_class",
            "model",
        ],
        how="left",
    )

    return by_seed, overall


# ---------------------------------------------------------
# Main
# ---------------------------------------------------------

def main() -> None:

    warnings.filterwarnings(
        "ignore",
        category=FutureWarning,
    )

    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    all_results = []

    for sampling_seed in SAMPLING_SEEDS:

        print(
            f"\n{'=' * 80}\n"
            f"SAMPLING SEED: {sampling_seed}\n"
            f"{'=' * 80}",
            flush=True,
        )

        data = {
            name: sampling.load_dataset(
                path,
                name,
                sampling_seed,
            )
            for name, path in base.FILES.items()
        }

        controls_1 = base.get_control_features(
            data["Infil1"],
            data["Infil2"],
        )

        controls_2 = base.get_control_features(
            data["Infil2"],
            data["Infil1"],
        )

        controls = sorted(
            set(controls_1) & set(controls_2)
        )

        if len(controls) != 50:
            raise ValueError(
                "Expected exactly 50 control features, "
                f"but found {len(controls)}"
            )

        if not all(
            flag in data[name].columns
            for name in data
            for flag in base.FLAGS
        ):
            raise ValueError(
                "One or more expected TCP flags are missing "
                "from the dataset columns"
            )

        print(
            f"Control features: {len(controls)}",
            flush=True,
        )

        print(
            f"All TCP flags: {len(base.FLAGS)}",
            flush=True,
        )

        for class_label in [0, 1]:

            print(
                f"\n--- CLASS: {CLASS_LABELS[class_label]} ---",
                flush=True,
            )

            class_data = {
                name: df.loc[
                    df["class_label"] == class_label
                ].copy()
                for name, df in data.items()
            }

            for name, df in class_data.items():

                if len(df) == 0 or df["target"].nunique() != 2:
                    raise ValueError(
                        f"{name}, class={class_label}: "
                        "insufficient data or only one target class"
                    )

                print(
                    f"{name}: n={len(df)}, "
                    f"target prevalence={df['target'].mean():.5f}, "
                    f"target counts="
                    f"{df['target'].value_counts().to_dict()}",
                    flush=True,
                )

            all_results.extend(
                evaluate_direction(
                    class_data["Infil1"],
                    class_data["Infil2"],
                    "Infil1",
                    "Infil2",
                    class_label,
                    controls,
                    sampling_seed,
                )
            )

            all_results.extend(
                evaluate_direction(
                    class_data["Infil2"],
                    class_data["Infil1"],
                    "Infil2",
                    "Infil1",
                    class_label,
                    controls,
                    sampling_seed,
                )
            )

    results = pd.DataFrame(all_results)

    metrics_path = (
        OUTPUT_DIR / "tcp_flags_group_ablation_metrics.csv"
    )

    by_seed_path = (
        OUTPUT_DIR / "tcp_flags_group_ablation_summary_by_seed.csv"
    )

    summary_path = (
        OUTPUT_DIR / "tcp_flags_group_ablation_summary.csv"
    )

    # Exclusive creation prevents accidental overwriting.
    results.to_csv(
        metrics_path,
        index=False,
        mode="x",
    )

    by_seed, summary = build_summaries(results)

    by_seed.to_csv(
        by_seed_path,
        index=False,
        mode="x",
    )

    summary.to_csv(
        summary_path,
        index=False,
        mode="x",
    )

    print("\n=== OVERALL SUMMARY ===")
    print(summary.to_string(index=False))

    print(f"\nSaved metrics: {metrics_path}")
    print(f"Saved per-seed summary: {by_seed_path}")
    print(f"Saved overall summary: {summary_path}")


if __name__ == "__main__":
    main()
