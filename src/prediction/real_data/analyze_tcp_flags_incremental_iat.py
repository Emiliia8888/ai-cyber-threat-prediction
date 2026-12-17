from __future__ import annotations

from pathlib import Path
import warnings

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

from sklearn.ensemble import ExtraTreesClassifier
from sklearn.impute import SimpleImputer
from sklearn.metrics import (
    average_precision_score,
    balanced_accuracy_score,
    roc_auc_score,
)
from sklearn.model_selection import StratifiedShuffleSplit
from sklearn.pipeline import Pipeline


# ---------------------------------------------------------
# Configuration
# ---------------------------------------------------------

DATA_DIR = Path.home() / "Desktop" / "CSE-CIC-IDS2018"

FILES = {
    "Infil1": DATA_DIR / (
        "Infil1-Wednesday-28-02-2018_TrafficForML_CICFlowMeter.parquet"
    ),
    "Infil2": DATA_DIR / (
        "Infil2-Thursday-01-03-2018_TrafficForML_CICFlowMeter.parquet"
    ),
}

OUTPUT_DIR = Path(
    "reports/behavior_relabeling_v2/tcp_flags_incremental_iat"
)

PROTOCOL = 6
SAMPLE_PER_CLASS = 20_000
N_SPLITS = 5
TEST_SIZE = 0.25
RANDOM_STATE = 42
TARGET_THRESHOLD = 1000

FLAGS = [
    "ECE Flag Count",
    "RST Flag Count",
    "PSH Flag Count",
    "CWE Flag Count",
    "URG Flag Count",
    "SYN Flag Count",
    "ACK Flag Count",
]

EXCLUDED_COLUMNS = {
    "Protocol",
    "Label",
    "target",
    "scenario",
    "role",
    "timestamp",
    "Timestamp",
    "Flow ID",
}

IAT_COLUMNS = {
    "Flow IAT Mean",
    "Flow IAT Std",
    "Flow IAT Max",
    "Flow IAT Min",
    "Fwd IAT Total",
    "Fwd IAT Mean",
    "Fwd IAT Std",
    "Fwd IAT Max",
    "Fwd IAT Min",
    "Bwd IAT Total",
    "Bwd IAT Mean",
    "Bwd IAT Std",
    "Bwd IAT Max",
    "Bwd IAT Min",
}

MODEL_CONFIG = {
    "n_estimators": 500,
    "min_samples_leaf": 2,
    "max_features": 1.0,
    "class_weight": "balanced",
    "n_jobs": -1,
}


# ---------------------------------------------------------
# Data loading
# ---------------------------------------------------------

def normalize_labels(series: pd.Series) -> pd.Series:
    labels = (
        series.astype(str)
        .str.strip()
        .str.lower()
        .str.replace(r"[^a-z]", "", regex=True)
    )

    mapping = {
        "benign": 0,
        "infilteration": 1,
        "infiltration": 1,
    }

    return labels.map(mapping)


def is_numeric_arrow_type(dtype) -> bool:
    return (
        pa.types.is_integer(dtype)
        or pa.types.is_floating(dtype)
        or pa.types.is_decimal(dtype)
    )


def load_dataset(path: Path, dataset_name: str) -> pd.DataFrame:
    print(f"\nLoading {dataset_name}: {path.name}", flush=True)

    if not path.exists():
        raise FileNotFoundError(path)

    schema = pq.read_schema(path)
    schema_names = schema.names

    required = {
        "Protocol",
        "Label",
        "Flow IAT Min",
        *FLAGS,
    }

    missing = required - set(schema_names)

    if missing:
        raise ValueError(
            f"{dataset_name}: missing required columns: {sorted(missing)}"
        )

    # Select only genuinely numeric columns, based on Parquet schema.
    numeric_candidates = [
        field.name
        for field in schema
        if is_numeric_arrow_type(field.type)
        and field.name not in EXCLUDED_COLUMNS
        and field.name not in IAT_COLUMNS
    ]

    selected = list(
        dict.fromkeys(
            ["Protocol", "Label", "Flow IAT Min"]
            + numeric_candidates
        )
    )

    df = pq.read_table(
        path,
        columns=selected,
    ).to_pandas()

    df["Protocol"] = pd.to_numeric(
        df["Protocol"],
        errors="coerce",
    )

    df = df.loc[df["Protocol"] == PROTOCOL].copy()

    df["class_label"] = normalize_labels(df["Label"])
    df = df.loc[df["class_label"].isin([0, 1])].copy()

    df["Flow IAT Min"] = pd.to_numeric(
        df["Flow IAT Min"],
        errors="coerce",
    )

    df = df.replace([np.inf, -np.inf], np.nan)

    df = df.dropna(
        subset=["Flow IAT Min", "class_label"]
    ).copy()

    # Target: high Flow IAT Min regime.
    df["target"] = (
        df["Flow IAT Min"] > TARGET_THRESHOLD
    ).astype(int)

    # Sample equally from Benign and Infiltration.
    rng = np.random.default_rng(RANDOM_STATE)
    sampled_parts = []

    for label in [0, 1]:
        part = df.loc[df["class_label"] == label]

        n = min(SAMPLE_PER_CLASS, len(part))

        if n == 0:
            raise ValueError(
                f"{dataset_name}: class {label} has no usable rows"
            )

        indices = rng.choice(
            part.index.to_numpy(),
            size=n,
            replace=False,
        )

        sampled_parts.append(df.loc[indices].copy())

    result = pd.concat(
        sampled_parts,
        ignore_index=True,
    )

    target_counts = result["target"].value_counts().to_dict()

    if result["target"].nunique() != 2:
        raise ValueError(
            f"{dataset_name}: target has only one class after sampling: "
            f"{target_counts}"
        )

    print(
        f"{dataset_name}: sampled {len(result)} rows; "
        f"class counts={result['class_label'].value_counts().to_dict()}; "
        f"target counts={target_counts}",
        flush=True,
    )

    return result


# ---------------------------------------------------------
# Feature construction
# ---------------------------------------------------------

def get_control_features(
    source: pd.DataFrame,
    target: pd.DataFrame,
) -> list[str]:

    common = sorted(
        set(source.columns) & set(target.columns)
    )

    excluded = (
        EXCLUDED_COLUMNS
        | IAT_COLUMNS
        | {
            "FIN Flag Count",
            "Bwd PSH Flags",
            "Fwd PSH Flags",
            "Bwd URG Flags",
            "Fwd URG Flags",
            "Flow IAT Min",
            "class_label",
            "target",
        }
    )

    controls = []

    for column in common:
        if column in excluded or column in FLAGS:
            continue

        # The loader already selected genuine numeric Parquet columns.
        if (
            pd.api.types.is_numeric_dtype(source[column])
            and pd.api.types.is_numeric_dtype(target[column])
        ):
            controls.append(column)

    if not controls:
        raise ValueError("No common numeric control features found")

    return controls


# ---------------------------------------------------------
# Model
# ---------------------------------------------------------

def make_model(seed: int) -> Pipeline:
    return Pipeline(
        steps=[
            (
                "imputer",
                SimpleImputer(
                    strategy="median",
                    keep_empty_features=True,
                ),
            ),
            (
                "classifier",
                ExtraTreesClassifier(
                    **MODEL_CONFIG,
                    random_state=seed,
                ),
            ),
        ]
    )


# ---------------------------------------------------------
# Transfer evaluation
# ---------------------------------------------------------

def evaluate_direction(
    source: pd.DataFrame,
    target: pd.DataFrame,
    source_name: str,
    target_name: str,
    control_features: list[str],
) -> list[dict]:

    results = []

    y_source = source["target"].to_numpy(dtype=int)
    y_target = target["target"].to_numpy(dtype=int)

    if len(np.unique(y_target)) != 2:
        raise ValueError(
            f"{target_name}: test target must contain both classes"
        )

    splitter = StratifiedShuffleSplit(
        n_splits=N_SPLITS,
        test_size=TEST_SIZE,
        random_state=RANDOM_STATE,
    )

    model_features = {
        "M1_controls": control_features,
        "M2_controls_plus_flags": control_features + FLAGS,
        "M3_flags_only": FLAGS,
    }

    for split_id, (train_idx, _) in enumerate(
        splitter.split(source, y_source),
        start=1,
    ):
        X_train_source = source.iloc[train_idx]
        y_train = y_source[train_idx]

        if len(np.unique(y_train)) != 2:
            raise ValueError(
                f"{source_name}: split {split_id} has only one target class"
            )

        print(
            f"\n{source_name} -> {target_name}: "
            f"split {split_id}/{N_SPLITS}",
            flush=True,
        )

        split_results = {}

        for model_name, features in model_features.items():
            X_train = X_train_source[features]
            X_test = target[features]

            model = make_model(
                RANDOM_STATE + split_id
            )

            # Imputer and classifier are fitted on source training data only.
            model.fit(X_train, y_train)

            probabilities = model.predict_proba(X_test)[:, 1]
            predictions = (probabilities >= 0.5).astype(int)

            row = {
                "source": source_name,
                "target": target_name,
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

        # Paired incremental comparison: M2 minus M1.
        m1 = split_results["M1_controls"]
        m2 = split_results["M2_controls_plus_flags"]

        delta = {
            "source": source_name,
            "target": target_name,
            "split": split_id,
            "model": "M2_minus_M1",
            "n_train": len(train_idx),
            "n_test": len(target),
            "train_target_prevalence": float(y_train.mean()),
            "test_target_prevalence": float(y_target.mean()),
            "PR_AUC": m2["PR_AUC"] - m1["PR_AUC"],
            "ROC_AUC": m2["ROC_AUC"] - m1["ROC_AUC"],
            "Balanced_Accuracy": (
                m2["Balanced_Accuracy"] - m1["Balanced_Accuracy"]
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

    data = {
        name: load_dataset(path, name)
        for name, path in FILES.items()
    }

    controls_1 = get_control_features(
        data["Infil1"],
        data["Infil2"],
    )

    controls_2 = get_control_features(
        data["Infil2"],
        data["Infil1"],
    )

    controls = sorted(
        set(controls_1) & set(controls_2)
    )

    if not controls:
        raise ValueError("No shared control features between datasets")

    print(
        f"\nNumber of control features: {len(controls)}",
        flush=True,
    )
    print(
        f"Number of TCP flags: {len(FLAGS)}",
        flush=True,
    )
    print(
        "Control features:",
        controls,
        flush=True,
    )

    all_results = []

    all_results.extend(
        evaluate_direction(
            data["Infil1"],
            data["Infil2"],
            "Infil1",
            "Infil2",
            controls,
        )
    )

    all_results.extend(
        evaluate_direction(
            data["Infil2"],
            data["Infil1"],
            "Infil2",
            "Infil1",
            controls,
        )
    )

    results = pd.DataFrame(all_results)

    results_path = (
        OUTPUT_DIR / "tcp_flags_incremental_metrics.csv"
    )

    results.to_csv(
        results_path,
        index=False,
    )

    summary = (
        results.groupby(
            ["source", "target", "model"]
        )[
            [
                "PR_AUC",
                "ROC_AUC",
                "Balanced_Accuracy",
            ]
        ]
        .agg(["mean", "std"])
        .reset_index()
    )

    summary_path = (
        OUTPUT_DIR / "tcp_flags_incremental_summary.csv"
    )

    summary.to_csv(
        summary_path,
        index=False,
    )

    print("\n=== SUMMARY ===")
    print(summary.to_string(index=False))

    print(f"\nSaved metrics: {results_path}")
    print(f"Saved summary: {summary_path}")


if __name__ == "__main__":
    main()
