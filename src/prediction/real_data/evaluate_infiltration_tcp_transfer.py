
from pathlib import Path
import sys

import numpy as np
import pandas as pd

from sklearn.impute import SimpleImputer
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)

SCRIPT_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(SCRIPT_DIR))

from compare_infiltration_feature_engineering import (
    FILES,
    OUTPUT_DIR,
    build_models,
    get_common_numeric_features,
    load_transfer_pair,
)


PROTOCOL = 6  # TCP


def calculate_metrics(y_true, probabilities):
    predictions = (probabilities >= 0.5).astype(int)

    tn, fp, fn, tp = confusion_matrix(
        y_true, predictions, labels=[0, 1]
    ).ravel()

    return {
        "accuracy": accuracy_score(y_true, predictions),
        "f1": f1_score(y_true, predictions, zero_division=0),
        "precision": precision_score(
            y_true, predictions, zero_division=0
        ),
        "recall": recall_score(
            y_true, predictions, zero_division=0
        ),
        "fpr": fp / (fp + tn) if tn + fp else np.nan,
        "roc_auc": roc_auc_score(y_true, probabilities),
        "pr_auc": average_precision_score(y_true, probabilities),
        "tn": tn,
        "fp": fp,
        "fn": fn,
        "tp": tp,
    }


def evaluate_direction(source_name, target_name):
    print(f"\n{'=' * 75}")
    print(f"TCP TRANSFER: {source_name} -> {target_name}")
    print(f"{'=' * 75}")

    shared_features = get_common_numeric_features(
        [
            FILES[source_name],
            FILES[target_name],
        ],
        protocol=PROTOCOL,
    )

    print(f"Common baseline features: {len(shared_features)}")

    (
        X_source,
        X_source_eng,
        y_source,
        X_target,
        X_target_eng,
        y_target,
        removed_overlap_count,
    ) = load_transfer_pair(
        FILES[source_name],
        FILES[target_name],
        shared_features,
        protocol=PROTOCOL,
        random_state=42,
    )

    if not X_source.columns.equals(X_target.columns):
        raise ValueError(
            "Source and target baseline feature schemas do not match."
        )
    if not X_source_eng.columns.equals(X_target_eng.columns):
        raise ValueError(
            "Source and target engineered feature schemas do not match."
        )

    print(
        f"Source rows after pre-sampling overlap filtering: "
        f"{len(X_source):,}"
    )
    print(
        f"Exact overlapping source rows removed before sampling: "
        f"{removed_overlap_count:,}"
    )
    print(
        f"Target rows (unchanged by overlap filtering): "
        f"{len(X_target):,}"
    )

    feature_sets = {
        "Baseline_common": (X_source, X_target),
        "Engineered": (X_source_eng, X_target_eng),
    }

    results = []

    for feature_set_name, (X_train, X_test) in feature_sets.items():
        if not X_train.columns.equals(X_test.columns):
            raise ValueError(
                f"{feature_set_name}: source and target columns do not match."
            )

        imputer = SimpleImputer(
            strategy="median",
            keep_empty_features=True,
        )

        X_train_imp = imputer.fit_transform(X_train)
        X_test_imp = imputer.transform(X_test)

        for model_name, model in build_models().items():
            print(f"\nTraining {model_name} | {feature_set_name}")

            model.fit(X_train_imp, y_source)

            probabilities = model.predict_proba(X_test_imp)[:, 1]

            metrics = calculate_metrics(y_target, probabilities)

            results.append({
                "protocol": "TCP",
                "source": source_name,
                "target": target_name,
                "feature_set": feature_set_name,
                "model": model_name,
                **metrics,
            })

            print(
                f"ROC-AUC={metrics['roc_auc']:.4f} | "
                f"PR-AUC={metrics['pr_auc']:.4f} | "
                f"F1={metrics['f1']:.4f} | "
                f"Recall={metrics['recall']:.4f} | "
                f"FPR={metrics['fpr']:.4f}"
            )

    return results


def main():
    all_results = []

    all_results.extend(
        evaluate_direction("Infil1", "Infil2")
    )

    all_results.extend(
        evaluate_direction("Infil2", "Infil1")
    )

    details = pd.DataFrame(all_results)

    output_path = (
        OUTPUT_DIR / "infiltration_tcp_transfer.csv"
    )
    details.to_csv(output_path, index=False)

    print("\n" + "=" * 75)
    print("TCP CROSS-SCENARIO TRANSFER COMPARISON")
    print("=" * 75)

    columns = [
        "source", "target", "feature_set", "model",
        "accuracy", "f1", "precision", "recall",
        "fpr", "roc_auc", "pr_auc",
    ]

    print(details[columns].round(4).to_string(index=False))

    print("\nSaved:", output_path)


if __name__ == "__main__":
    main()
