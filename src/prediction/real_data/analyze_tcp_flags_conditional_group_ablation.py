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


base = sampling.base

OUTPUT_DIR = Path(
    "reports/behavior_relabeling_v2/"
    "tcp_flags_conditional_group_ablation"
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

# The six groups form an exact partition of the 50 control features.
FEATURE_GROUPS = {
    "temporal_activity": [
        "Flow Duration",
        "Active Max",
        "Active Mean",
        "Active Min",
        "Active Std",
        "Idle Max",
        "Idle Mean",
        "Idle Min",
        "Idle Std",
    ],

    "packet_rates": [
        "Flow Bytes/s",
        "Flow Packets/s",
        "Fwd Packets/s",
        "Bwd Packets/s",
    ],

    "packet_lengths": [
        "Avg Bwd Segment Size",
        "Avg Fwd Segment Size",
        "Avg Packet Size",
        "Bwd Packet Length Max",
        "Bwd Packet Length Mean",
        "Bwd Packet Length Min",
        "Bwd Packet Length Std",
        "Fwd Packet Length Max",
        "Fwd Packet Length Mean",
        "Fwd Packet Length Min",
        "Fwd Packet Length Std",
        "Packet Length Max",
        "Packet Length Mean",
        "Packet Length Min",
        "Packet Length Std",
        "Packet Length Variance",
        "Fwd Seg Size Min",
    ],

    "direction_counts": [
        "Bwd Header Length",
        "Bwd Packets Length Total",
        "Down/Up Ratio",
        "Fwd Act Data Packets",
        "Fwd Header Length",
        "Fwd Packets Length Total",
        "Subflow Bwd Bytes",
        "Subflow Bwd Packets",
        "Subflow Fwd Bytes",
        "Subflow Fwd Packets",
        "Total Backward Packets",
        "Total Fwd Packets",
    ],

    "tcp_window": [
        "Init Fwd Win Bytes",
        "Init Bwd Win Bytes",
    ],

    "bulk_features": [
        "Bwd Avg Bulk Rate",
        "Bwd Avg Bytes/Bulk",
        "Bwd Avg Packets/Bulk",
        "Fwd Avg Bulk Rate",
        "Fwd Avg Bytes/Bulk",
        "Fwd Avg Packets/Bulk",
    ],
}


def validate_feature_groups(controls: list[str]) -> None:
    flattened = [
        feature
        for group in FEATURE_GROUPS.values()
        for feature in group
    ]

    if len(flattened) != len(set(flattened)):
        raise ValueError("Feature groups contain duplicate features.")

    if set(flattened) != set(controls):
        missing = sorted(set(controls) - set(flattened))
        extra = sorted(set(flattened) - set(controls))

        raise ValueError(
            "Feature groups do not match the 50 controls.\n"
            f"Missing: {missing}\n"
            f"Extra: {extra}"
        )

    print("\nFEATURE GROUP VALIDATION")
    for name, features in FEATURE_GROUPS.items():
        print(f"{name}: {len(features)} features")

    print(f"Total: {len(flattened)} features")
    print("Validation passed.", flush=True)


def get_comparisons(
    controls: list[str],
) -> dict[str, list[str]]:
    comparisons = {
        "full_controls": controls,
    }

    for group_name, group_features in FEATURE_GROUPS.items():
        comparisons[f"without_{group_name}"] = [
            feature
            for feature in controls
            if feature not in group_features
        ]

    return comparisons


def evaluate_direction(
    source: pd.DataFrame,
    target: pd.DataFrame,
    source_name: str,
    target_name: str,
    class_label: int,
    controls: list[str],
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

    comparisons = get_comparisons(controls)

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

        print(
            f"\n{source_name} -> {target_name} | "
            f"{CLASS_LABELS[class_label]} | "
            f"seed={sampling_seed} | "
            f"split {split_id}/{base.N_SPLITS}",
            flush=True,
        )

        for comparison_name, features in comparisons.items():

            model_results = {}

            configurations = {
                "without_flags": features,
                "with_flags": features + base.FLAGS,
            }

            for model_name, model_features in configurations.items():

                model = base.make_model(
                    base.RANDOM_STATE + split_id
                )

                model.fit(
                    X_train_source[model_features],
                    y_train,
                )

                probabilities = model.predict_proba(
                    target[model_features]
                )[:, 1]

                predictions = (
                    probabilities >= 0.5
                ).astype(int)

                row = {
                    "sampling_seed": sampling_seed,
                    "source": source_name,
                    "target": target_name,
                    "class_label": class_label,
                    "traffic_class": CLASS_LABELS[class_label],
                    "split": split_id,
                    "comparison": comparison_name,
                    "model": model_name,
                    "n_features": len(model_features),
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
                model_results[model_name] = row

                print(
                    f"{comparison_name} | {model_name} | "
                    f"features={len(model_features)} | "
                    f"PR_AUC={row['PR_AUC']:.5f} | "
                    f"ROC_AUC={row['ROC_AUC']:.5f} | "
                    f"BA={row['Balanced_Accuracy']:.5f}",
                    flush=True,
                )

            without_flags = model_results["without_flags"]
            with_flags = model_results["with_flags"]

            delta = {
                "sampling_seed": sampling_seed,
                "source": source_name,
                "target": target_name,
                "class_label": class_label,
                "traffic_class": CLASS_LABELS[class_label],
                "split": split_id,
                "comparison": comparison_name,
                "model": "flags_increment",
                "n_features": len(features) + len(base.FLAGS),
                "n_train": len(train_idx),
                "n_test": len(target),
                "train_target_prevalence": float(y_train.mean()),
                "test_target_prevalence": float(y_target.mean()),
            }

            for metric in METRICS:
                delta[metric] = (
                    with_flags[metric] - without_flags[metric]
                )

            results.append(delta)

            print(
                f"{comparison_name} | FLAGS INCREMENT | "
                f"PR_AUC={delta['PR_AUC']:+.5f} | "
                f"ROC_AUC={delta['ROC_AUC']:+.5f} | "
                f"BA={delta['Balanced_Accuracy']:+.5f}",
                flush=True,
            )

    return results


def build_summaries(
    results: pd.DataFrame,
) -> tuple[pd.DataFrame, pd.DataFrame]:

    group_columns = [
        "source",
        "target",
        "class_label",
        "traffic_class",
        "comparison",
        "model",
        "sampling_seed",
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
                "comparison",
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

    delta_seed_means = seed_means[
        seed_means["model"] == "flags_increment"
    ]

    stability = (
        delta_seed_means.groupby(
            [
                "source",
                "target",
                "class_label",
                "traffic_class",
                "comparison",
                "model",
            ]
        )["PR_AUC"]
        .agg(
            positive_PR_AUC_seeds=lambda x: int((x > 0).sum()),
            negative_PR_AUC_seeds=lambda x: int((x < 0).sum()),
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
            "comparison",
            "model",
        ],
        how="left",
    )

    return by_seed, overall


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
                f"Expected 50 controls, found {len(controls)}"
            )

        validate_feature_groups(controls)

        print(f"\nTCP flags: {len(base.FLAGS)}", flush=True)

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
        OUTPUT_DIR / "tcp_flags_conditional_group_metrics.csv"
    )
    by_seed_path = (
        OUTPUT_DIR / "tcp_flags_conditional_group_summary_by_seed.csv"
    )
    summary_path = (
        OUTPUT_DIR / "tcp_flags_conditional_group_summary.csv"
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
