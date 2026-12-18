
from pathlib import Path

import numpy as np
import pandas as pd

from sklearn.impute import SimpleImputer
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    roc_auc_score,
    average_precision_score,
)

from compare_infiltration_feature_engineering import (
    FILES,
    build_models,
    OUTPUT_DIR,
)

from evaluate_infiltration_tcp_transfer import load_tcp_scenario


# ============================================================
# CONFIGURATION
# ============================================================

SEEDS = [42, 123, 2024, 7, 99]
THRESHOLD = 0.5

DETAILS_FILE = OUTPUT_DIR / "tcp_feature_groups_details.csv"
SUMMARY_FILE = OUTPUT_DIR / "tcp_feature_groups_summary.csv"


# ============================================================
# LOAD TCP SCENARIOS
# ============================================================

def load_scenario(name):
    print(f"Loading {name}...")

    X_base, _, y = load_tcp_scenario(FILES[name])

    X_base = X_base.reset_index(drop=True)
    y = np.asarray(y, dtype=int)

    if len(X_base) != len(y):
        raise ValueError(
            f"{name}: feature and label counts do not match"
        )

    if set(np.unique(y)) != {0, 1}:
        raise ValueError(
            f"{name}: expected both classes 0 and 1"
        )

    return X_base, y


# ============================================================
# REMOVE EXACT SOURCE-TARGET OVERLAPS
# ============================================================

def remove_exact_overlaps(X_source, y_source, X_target):
    if list(X_source.columns) != list(X_target.columns):
        raise ValueError("Source and target columns do not match")

    source_hashes = pd.util.hash_pandas_object(
        X_source,
        index=False,
    ).to_numpy()

    target_hashes = pd.util.hash_pandas_object(
        X_target,
        index=False,
    ).to_numpy()

    target_hash_set = np.unique(target_hashes)

    keep_mask = ~np.isin(source_hashes, target_hash_set)

    removed = int((~keep_mask).sum())

    X_clean = X_source.loc[keep_mask].reset_index(drop=True)
    y_clean = y_source[keep_mask]

    return X_clean, y_clean, removed


# ============================================================
# FEATURE GROUPS
# ============================================================

def build_feature_groups(columns):
    timing_tokens = (
        "iat",
        "active",
        "idle",
        "flow duration",
    )

    packet_tokens = (
        "packet length",
        "packets length",
        "packet size",
        "segment size",
    )

    timing_features = [
        col for col in columns
        if any(token in col.lower() for token in timing_tokens)
    ]

    packet_features = [
        col for col in columns
        if any(token in col.lower() for token in packet_tokens)
    ]

    groups = {
        "baseline_all_features": list(columns),

        "without_timing": [
            col for col in columns
            if col not in timing_features
        ],

        "without_packet_length": [
            col for col in columns
            if col not in packet_features
        ],

        "timing_only": timing_features,
    }

    print("\nFEATURE GROUP SIZES")
    print("=" * 70)

    for name, features in groups.items():
        print(f"{name:30s}: {len(features)} features")

    if any(not features for features in groups.values()):
        raise ValueError("A feature group is empty")

    return groups


# ============================================================
# METRICS
# ============================================================

def calculate_metrics(y_true, probabilities):
    predictions = (
        probabilities >= THRESHOLD
    ).astype(int)

    tn, fp, fn, tp = confusion_matrix(
        y_true,
        predictions,
        labels=[0, 1],
    ).ravel()

    return {
        "accuracy": accuracy_score(y_true, predictions),

        "precision": precision_score(
            y_true,
            predictions,
            zero_division=0,
        ),

        "recall": recall_score(
            y_true,
            predictions,
            zero_division=0,
        ),

        "f1": f1_score(
            y_true,
            predictions,
            zero_division=0,
        ),

        "fpr": fp / (fp + tn) if (fp + tn) else np.nan,

        "roc_auc": roc_auc_score(
            y_true,
            probabilities,
        ),

        "pr_auc": average_precision_score(
            y_true,
            probabilities,
        ),

        "TN": int(tn),
        "FP": int(fp),
        "FN": int(fn),
        "TP": int(tp),
    }


# ============================================================
# EVALUATE ONE TRANSFER DIRECTION
# ============================================================

def evaluate_direction(
    source_name,
    target_name,
    X_source,
    y_source,
    X_target,
    y_target,
    groups,
):
    print("\n" + "=" * 85)
    print(f"TCP TRANSFER: {source_name} -> {target_name}")
    print("=" * 85)

    X_source, y_source, removed = remove_exact_overlaps(
        X_source,
        y_source,
        X_target,
    )

    print(f"Exact overlapping source rows removed: {removed}")
    print(f"Source rows remaining: {len(X_source):,}")
    print(f"Target rows: {len(X_target):,}")

    results = []

    for group_name, features in groups.items():

        print(
            f"\nEvaluating {group_name}: "
            f"{len(features)} features"
        )

        X_train = X_source[features]
        X_test = X_target[features]

        for seed in SEEDS:

            # Imputation is fitted only on source data.
            imputer = SimpleImputer(strategy="median")

            X_train_imp = imputer.fit_transform(X_train)
            X_test_imp = imputer.transform(X_test)

            # Fresh XGBoost model for each seed.
            model = build_models()["XGBoost"]
            model.set_params(random_state=seed)

            model.fit(X_train_imp, y_source)

            probabilities = model.predict_proba(
                X_test_imp
            )[:, 1]

            metrics = calculate_metrics(
                y_target,
                probabilities,
            )

            results.append({
                "source": source_name,
                "target": target_name,
                "feature_group": group_name,
                "feature_count": len(features),
                "seed": seed,
                "threshold": THRESHOLD,
                "source_rows": len(X_source),
                "target_rows": len(X_target),
                "overlaps_removed": removed,
                **metrics,
            })

        print(f"Completed {len(SEEDS)} seeds")

    return results


# ============================================================
# SUMMARY
# ============================================================

def create_summary(details):
    group_columns = [
        "source",
        "target",
        "feature_group",
        "feature_count",
    ]

    metrics = [
        "accuracy",
        "precision",
        "recall",
        "f1",
        "fpr",
        "roc_auc",
        "pr_auc",
    ]

    aggregations = {}

    for metric in metrics:
        aggregations[f"{metric}_mean"] = (metric, "mean")
        aggregations[f"{metric}_std"] = (metric, "std")

    summary = (
        details
        .groupby(group_columns)
        .agg(**aggregations)
        .reset_index()
    )

    return summary


# ============================================================
# MAIN
# ============================================================

def main():
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    print("\nLoading TCP scenarios...\n")

    X1, y1 = load_scenario("Infil1")
    X2, y2 = load_scenario("Infil2")

    if list(X1.columns) != list(X2.columns):
        raise ValueError(
            "Infil1 and Infil2 feature columns differ"
        )

    print(f"\nCommon features: {len(X1.columns)}")
    print(f"Infil1 rows: {len(X1):,}")
    print(f"Infil2 rows: {len(X2):,}")

    print("\nClass counts:")
    print("Infil1:", dict(pd.Series(y1).value_counts().sort_index()))
    print("Infil2:", dict(pd.Series(y2).value_counts().sort_index()))

    groups = build_feature_groups(X1.columns)

    all_results = []

    # Infil1 -> Infil2
    all_results.extend(
        evaluate_direction(
            "Infil1",
            "Infil2",
            X1,
            y1,
            X2,
            y2,
            groups,
        )
    )

    # Infil2 -> Infil1
    all_results.extend(
        evaluate_direction(
            "Infil2",
            "Infil1",
            X2,
            y2,
            X1,
            y1,
            groups,
        )
    )

    details = pd.DataFrame(all_results)
    details.to_csv(DETAILS_FILE, index=False)

    summary = create_summary(details)
    summary.to_csv(SUMMARY_FILE, index=False)

    print("\n" + "=" * 100)
    print("FINAL FEATURE GROUP COMPARISON")
    print("=" * 100)

    print(
        summary.to_string(
            index=False,
            float_format=lambda value: f"{value:.4f}",
        )
    )

    print("\nSaved files:")
    print(DETAILS_FILE)
    print(SUMMARY_FILE)

    print("\nExperiment completed successfully.")


if __name__ == "__main__":
    main()
