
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

from evaluate_infiltration_tcp_transfer import load_tcp_scenario, FILES
from compare_infiltration_feature_engineering import build_models, OUTPUT_DIR


def evaluate_direction(source_name, target_name):
    print(f"\n{'=' * 70}")
    print(f"{source_name} -> {target_name}")
    print(f"{'=' * 70}")

    X_source, _, y_source = load_tcp_scenario(FILES[source_name])
    X_target, _, y_target = load_tcp_scenario(FILES[target_name])

    target_hashes = set(
        pd.util.hash_pandas_object(X_target, index=False).to_numpy()
    )
    source_hashes = pd.util.hash_pandas_object(
        X_source, index=False
    )

    overlap = source_hashes.isin(target_hashes).to_numpy()
    keep = ~overlap

    X_source = X_source.iloc[keep].reset_index(drop=True)
    y_source = y_source[keep]

    print(f"Exact source-target overlaps removed: {overlap.sum():,}")

    feature_sets = {
        "All_76": (X_source, X_target),
        "Without_Idle_Max": (
            X_source.drop(columns=["Idle Max"]),
            X_target.drop(columns=["Idle Max"]),
        ),
    }

    results = []

    for feature_set, (X_train, X_test) in feature_sets.items():
        imputer = SimpleImputer(
            strategy="median",
            keep_empty_features=True,
        )

        X_train_imp = imputer.fit_transform(X_train)
        X_test_imp = imputer.transform(X_test)

        model = build_models()["XGBoost"]
        model.fit(X_train_imp, y_source)

        probabilities = model.predict_proba(X_test_imp)[:, 1]
        predictions = (probabilities >= 0.5).astype(int)

        tn, fp, fn, tp = confusion_matrix(
            y_target, predictions, labels=[0, 1]
        ).ravel()

        metrics = {
            "accuracy": accuracy_score(y_target, predictions),
            "precision": precision_score(
                y_target, predictions, zero_division=0
            ),
            "recall": recall_score(
                y_target, predictions, zero_division=0
            ),
            "f1": f1_score(
                y_target, predictions, zero_division=0
            ),
            "fpr": fp / (fp + tn),
            "roc_auc": roc_auc_score(y_target, probabilities),
            "pr_auc": average_precision_score(y_target, probabilities),
        }

        print(f"\n{feature_set}")
        for name, value in metrics.items():
            print(f"{name}: {value:.4f}")

        results.append({
            "source": source_name,
            "target": target_name,
            "feature_set": feature_set,
            **metrics,
        })

    return results


def main():
    results = []

    results.extend(evaluate_direction("Infil1", "Infil2"))
    results.extend(evaluate_direction("Infil2", "Infil1"))

    details = pd.DataFrame(results)

    output_path = OUTPUT_DIR / "tcp_idle_max_ablation.csv"
    details.to_csv(output_path, index=False)

    print("\nFINAL COMPARISON")
    print(details.round(4).to_string(index=False))
    print("\nSaved:", output_path)


if __name__ == "__main__":
    main()
