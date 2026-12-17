from __future__ import annotations

import warnings
from pathlib import Path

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

THRESHOLDS = [500, 1000, 2000]

SAMPLING_SEEDS = sampling.SAMPLING_SEEDS

CLASS_LABELS = {
    0: "Benign",
    1: "Infiltration",
}

OUTPUT_DIR = Path(
    "reports/behavior_relabeling_v2/"
    "tcp_flags_threshold_sensitivity"
)

METRICS = [
    "PR_AUC",
    "ROC_AUC",
    "Balanced_Accuracy",
]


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
    threshold: int,
) -> list[dict]:

    results = []

    y_source = source["target"].to_numpy(dtype=int)
    y_target = target["target"].to_numpy(dtype=int)

    if len(np.unique(y_source)) != 2:
        raise ValueError(
            f"{source_name}, class={class_label}, "
            f"threshold={threshold}: "
            "source must contain both target classes"
        )

    if len(np.unique(y_target)) != 2:
        raise ValueError(
            f"{target_name}, class={class_label}, "
            f"threshold={threshold}: "
            "target must contain both target classes"
        )

    model_features = {
        "M1_controls": control_features,
        "M2_controls_plus_flags": (
            control_features + base.FLAGS
        ),
        "M3_flags_only": base.FLAGS,
    }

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
                f"threshold={threshold}, split={split_id}: "
                "training target has one class"
            )

        print(
            f"\nThreshold={threshold} | "
            f"{source_name} -> {target_name} | "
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

            model.fit(X_train, y_train)

            probabilities = model.predict_proba(
                X_test
            )[:, 1]

            predictions = (
                probabilities >= 0.5
            ).astype(int)

            row = {
                "threshold": threshold,
                "sampling_seed": sampling_seed,
                "source": source_name,
                "target": target_name,
                "class_label": class_label,
                "traffic_class": CLASS_LABELS[class_label],
                "split": split_id,
                "model": model_name,
                "n_features": len(features),
                "n_train": len(train_idx),
                "n_test": len(target),
                "train_target_prevalence": float(
                    y_train.mean()
                ),
                "test_target_prevalence": float(
                    y_target.mean()
                ),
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

        # Paired comparison: incremental contribution of flags.

        m1 = split_results["M1_controls"]
        m2 = split_results["M2_controls_plus_flags"]

        delta = {
            "threshold": threshold,
            "sampling_seed": sampling_seed,
            "source": source_name,
            "target": target_name,
            "class_label": class_label,
            "traffic_class": CLASS_LABELS[class_label],
            "split": split_id,
            "model": "M2_minus_M1",
            "n_features": (
                len(control_features) + len(base.FLAGS)
            ),
            "n_train": len(train_idx),
            "n_test": len(target),
            "train_target_prevalence": float(
                y_train.mean()
            ),
            "test_target_prevalence": float(
                y_target.mean()
            ),
            "PR_AUC": m2["PR_AUC"] - m1["PR_AUC"],
            "ROC_AUC": m2["ROC_AUC"] - m1["ROC_AUC"],
            "Balanced_Accuracy": (
                m2["Balanced_Accuracy"]
                - m1["Balanced_Accuracy"]
            ),
        }

        results.append(delta)

        print(
            "Increment from TCP flags (M2 - M1): "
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
        "threshold",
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
                "threshold",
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
        f"{column[0]}_{column[1]}"
        if column[1]
        else column[0]
        for column in overall.columns
    ]

    delta_seed_means = seed_means[
        seed_means["model"] == "M2_minus_M1"
    ]

    stability = (
        delta_seed_means.groupby(
            [
                "threshold",
                "source",
                "target",
                "class_label",
                "traffic_class",
                "model",
            ]
        )["PR_AUC"]
        .agg(
            positive_PR_AUC_seeds=lambda x: int(
                (x > 0).sum()
            ),
            negative_PR_AUC_seeds=lambda x: int(
                (x < 0).sum()
            ),
            zero_PR_AUC_seeds=lambda x: int(
                (x == 0).sum()
            ),
        )
        .reset_index()
    )

    overall = overall.merge(
        stability,
        on=[
            "threshold",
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

    print("\n=== TCP FLAGS THRESHOLD SENSITIVITY ===")
    print(f"Thresholds: {THRESHOLDS}")
    print(f"Sampling seeds: {SAMPLING_SEEDS}")
    print(f"Control features expected: 50")
    print(f"TCP flags: {len(base.FLAGS)}")

    for sampling_seed in SAMPLING_SEEDS:

        print(
            f"\n{'=' * 80}\n"
            f"SAMPLING SEED: {sampling_seed}\n"
            f"{'=' * 80}",
            flush=True,
        )

        # Load each dataset only once per sampling seed.
        # The selected rows are therefore identical across thresholds.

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
                f"Expected exactly 50 control features, "
                f"but found {len(controls)}"
            )

        print(
            f"Control features: {len(controls)}",
            flush=True,
        )

        for threshold in THRESHOLDS:

            print(
                f"\n{'-' * 70}\n"
                f"TARGET THRESHOLD: Flow IAT Min > {threshold}\n"
                f"{'-' * 70}",
                flush=True,
            )

            threshold_data = {}

            for name, original_df in data.items():

                df = original_df.copy()

                # Recalculate target without changing sampled rows.
                df["target"] = (
                    df["Flow IAT Min"] > threshold
                ).astype(int)

                target_counts = (
                    df["target"].value_counts().to_dict()
                )

                if df["target"].nunique() != 2:
                    raise ValueError(
                        f"{name}, threshold={threshold}: "
                        f"only one target class: {target_counts}"
                    )

                threshold_data[name] = df

                print(
                    f"{name}: rows={len(df)}, "
                    f"target prevalence={df['target'].mean():.5f}, "
                    f"target counts={target_counts}",
                    flush=True,
                )

            for class_label in [0, 1]:

                print(
                    f"\n--- CLASS: "
                    f"{CLASS_LABELS[class_label]} ---",
                    flush=True,
                )

                class_data = {
                    name: df.loc[
                        df["class_label"] == class_label
                    ].copy()
                    for name, df in threshold_data.items()
                }

                for name, df in class_data.items():

                    if (
                        len(df) == 0
                        or df["target"].nunique() != 2
                    ):
                        raise ValueError(
                            f"{name}, class={class_label}, "
                            f"threshold={threshold}: "
                            "insufficient data or only one "
                            "target class"
                        )

                    print(
                        f"{name}: n={len(df)}, "
                        f"target prevalence="
                        f"{df['target'].mean():.5f}, "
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
                        threshold,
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
                        threshold,
                    )
                )

    results = pd.DataFrame(all_results)

    metrics_path = (
        OUTPUT_DIR
        / "tcp_flags_threshold_sensitivity_metrics.csv"
    )

    by_seed_path = (
        OUTPUT_DIR
        / "tcp_flags_threshold_sensitivity_summary_by_seed.csv"
    )

    summary_path = (
        OUTPUT_DIR
        / "tcp_flags_threshold_sensitivity_summary.csv"
    )

    by_seed, summary = build_summaries(results)

    # Exclusive creation prevents accidental overwriting.

    results.to_csv(
        metrics_path,
        index=False,
        mode="x",
    )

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

    print(
        "\nCompleted threshold sensitivity experiment.",
        flush=True,
    )


if __name__ == "__main__":
    main()
