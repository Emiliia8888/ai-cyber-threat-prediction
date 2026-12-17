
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

import analyze_tcp_flags_incremental_iat as base


# ---------------------------------------------------------
# Configuration
# ---------------------------------------------------------

SAMPLING_SEEDS = [42, 123, 2026, 31415, 271828]

CONFIGURATIONS = {
    "Baseline_all_flags": base.FLAGS.copy(),
    "Without_ECE_RST": [
        flag for flag in base.FLAGS
        if flag not in {"ECE Flag Count", "RST Flag Count"}
    ],
    "Without_ACK_PSH": [
        flag for flag in base.FLAGS
        if flag not in {"ACK Flag Count", "PSH Flag Count"}
    ],
}

OUTPUT_DIR = base.OUTPUT_DIR

METRICS = [
    "PR_AUC",
    "ROC_AUC",
    "Balanced_Accuracy",
]


# ---------------------------------------------------------
# Data loading with variable sampling seed
# ---------------------------------------------------------

def load_dataset(
    path: Path,
    dataset_name: str,
    sampling_seed: int,
) -> pd.DataFrame:

    print(
        f"\nLoading {dataset_name}: {path.name}",
        flush=True,
    )

    if not path.exists():
        raise FileNotFoundError(path)

    schema = base.pq.read_schema(path)
    schema_names = schema.names

    required = {
        "Protocol",
        "Label",
        "Flow IAT Min",
        *base.FLAGS,
    }

    missing = required - set(schema_names)

    if missing:
        raise ValueError(
            f"{dataset_name}: missing required columns: "
            f"{sorted(missing)}"
        )

    numeric_candidates = [
        field.name
        for field in schema
        if base.is_numeric_arrow_type(field.type)
        and field.name not in base.EXCLUDED_COLUMNS
        and field.name not in base.IAT_COLUMNS
    ]

    selected = list(
        dict.fromkeys(
            ["Protocol", "Label", "Flow IAT Min"]
            + numeric_candidates
        )
    )

    df = base.pq.read_table(
        path,
        columns=selected,
    ).to_pandas()

    df["Protocol"] = pd.to_numeric(
        df["Protocol"],
        errors="coerce",
    )

    df = df.loc[
        df["Protocol"] == base.PROTOCOL
    ].copy()

    df["class_label"] = base.normalize_labels(
        df["Label"]
    )

    df = df.loc[
        df["class_label"].isin([0, 1])
    ].copy()

    df["Flow IAT Min"] = pd.to_numeric(
        df["Flow IAT Min"],
        errors="coerce",
    )

    df = df.replace(
        [np.inf, -np.inf],
        np.nan,
    )

    df = df.dropna(
        subset=["Flow IAT Min", "class_label"]
    ).copy()

    df["target"] = (
        df["Flow IAT Min"] > base.TARGET_THRESHOLD
    ).astype(int)

    # Different deterministic seed for each dataset.
    dataset_offset = (
        0 if dataset_name == "Infil1" else 1_000_003
    )

    rng = np.random.default_rng(
        sampling_seed + dataset_offset
    )

    sampled_parts = []

    for label in [0, 1]:

        part = df.loc[
            df["class_label"] == label
        ]

        n = min(
            base.SAMPLE_PER_CLASS,
            len(part),
        )

        if n == 0:
            raise ValueError(
                f"{dataset_name}: class {label} "
                "has no usable rows"
            )

        indices = rng.choice(
            part.index.to_numpy(),
            size=n,
            replace=False,
        )

        sampled_parts.append(
            df.loc[indices].copy()
        )

    result = pd.concat(
        sampled_parts,
        ignore_index=True,
    )

    target_counts = (
        result["target"].value_counts().to_dict()
    )

    if result["target"].nunique() != 2:
        raise ValueError(
            f"{dataset_name}: target has only one class: "
            f"{target_counts}"
        )

    print(
        f"{dataset_name}: "
        f"sampling_seed={sampling_seed}, "
        f"sampled_rows={len(result)}, "
        f"class_counts="
        f"{result['class_label'].value_counts().to_dict()}, "
        f"target_counts={target_counts}",
        flush=True,
    )

    return result


# ---------------------------------------------------------
# Evaluation
# ---------------------------------------------------------

def evaluate_direction(
    source: pd.DataFrame,
    target: pd.DataFrame,
    source_name: str,
    target_name: str,
    controls: list[str],
    sampling_seed: int,
) -> list[dict]:

    results = []

    y_source = source["target"].to_numpy(dtype=int)
    y_target = target["target"].to_numpy(dtype=int)

    if len(np.unique(y_target)) != 2:
        raise ValueError(
            f"{target_name}: target test must contain both classes"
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
                f"{source_name}: split {split_id} "
                "has only one target class"
            )

        print(
            f"\n{source_name} -> {target_name} | "
            f"sampling seed={sampling_seed} | "
            f"split={split_id}/{base.N_SPLITS}",
            flush=True,
        )

        split_results = {}

        for config_name, flags_to_use in CONFIGURATIONS.items():

            features = controls + flags_to_use

            model = base.make_model(
                base.RANDOM_STATE + split_id
            )

            X_train = X_train_source[features]
            X_test = target[features]

            # Fit preprocessing and model on source train only.
            model.fit(X_train, y_train)

            probabilities = model.predict_proba(
                X_test
            )[:, 1]

            predictions = (
                probabilities >= 0.5
            ).astype(int)

            row = {
                "sampling_seed": sampling_seed,
                "source": source_name,
                "target": target_name,
                "split": split_id,
                "model": config_name,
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
            split_results[config_name] = row

            print(
                f"{config_name}: "
                f"PR_AUC={row['PR_AUC']:.6f}, "
                f"ROC_AUC={row['ROC_AUC']:.6f}, "
                f"BA={row['Balanced_Accuracy']:.6f}",
                flush=True,
            )

        # Paired differences relative to the full baseline.
        baseline = split_results["Baseline_all_flags"]

        for config_name in [
            "Without_ECE_RST",
            "Without_ACK_PSH",
        ]:

            ablation = split_results[config_name]

            delta = {
                "sampling_seed": sampling_seed,
                "source": source_name,
                "target": target_name,
                "split": split_id,
                "model": f"{config_name}_minus_Baseline",
                "n_features": ablation["n_features"],
                "n_train": len(train_idx),
                "n_test": len(target),
                "train_target_prevalence": float(
                    y_train.mean()
                ),
                "test_target_prevalence": float(
                    y_target.mean()
                ),
            }

            for metric in METRICS:
                delta[metric] = (
                    ablation[metric] - baseline[metric]
                )

            results.append(delta)

            print(
                f"{config_name} - Baseline: "
                f"PR_AUC={delta['PR_AUC']:+.6f}, "
                f"ROC_AUC={delta['ROC_AUC']:+.6f}, "
                f"BA={delta['Balanced_Accuracy']:+.6f}",
                flush=True,
            )

    return results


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

    print("\n=== TCP FLAGS SAMPLING STABILITY ===")
    print(f"Sampling seeds: {SAMPLING_SEEDS}")
    print(f"Configurations: {list(CONFIGURATIONS)}")
    print(f"Splits per sampling seed: {base.N_SPLITS}")

    for sampling_seed in SAMPLING_SEEDS:

        print(
            "\n"
            + "=" * 70
            + f"\nSAMPLING SEED: {sampling_seed}"
            + "\n"
            + "=" * 70,
            flush=True,
        )

        data = {
            name: load_dataset(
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

        if not controls:
            raise ValueError(
                "No shared control features between datasets"
            )

        if len(controls) != 50:
            raise ValueError(
                f"Expected 50 control features, "
                f"found {len(controls)}"
            )

        print(
            f"Control features: {len(controls)}",
            flush=True,
        )

        all_results.extend(
            evaluate_direction(
                data["Infil1"],
                data["Infil2"],
                "Infil1",
                "Infil2",
                controls,
                sampling_seed,
            )
        )

        all_results.extend(
            evaluate_direction(
                data["Infil2"],
                data["Infil1"],
                "Infil2",
                "Infil1",
                controls,
                sampling_seed,
            )
        )

    results = pd.DataFrame(all_results)

    metrics_path = (
        OUTPUT_DIR
        / "tcp_flags_sampling_stability_metrics.csv"
    )

    summary_path = (
        OUTPUT_DIR
        / "tcp_flags_sampling_stability_summary.csv"
    )

    # mode='x' prevents accidental overwriting.
    results.to_csv(
        metrics_path,
        index=False,
        mode="x",
    )

    summary = (
        results.groupby(
            ["source", "target", "model"]
        )[METRICS]
        .agg(["mean", "std", "min", "max"])
        .reset_index()
    )

    summary.to_csv(
        summary_path,
        index=False,
        mode="x",
    )

    print("\n=== OVERALL SUMMARY ===")
    print(summary.to_string(index=False))

    print(f"\nSaved metrics: {metrics_path}")
    print(f"Saved summary: {summary_path}")

    print(
        "\nCompleted sampling stability experiment.",
        flush=True,
    )


if __name__ == "__main__":
    main()
