
from __future__ import annotations

import warnings

import numpy as np
import pandas as pd

import analyze_tcp_flags_incremental_iat as base


# ---------------------------------------------------------
# Configuration
# ---------------------------------------------------------

OUTPUT_DIR = base.OUTPUT_DIR

ABLATIONS = {
    "Baseline_all_flags": [],
    "Without_ACK": ["ACK Flag Count"],
    "Without_PSH": ["PSH Flag Count"],
    "Without_ECE": ["ECE Flag Count"],
    "Without_RST": ["RST Flag Count"],
    "Without_URG": ["URG Flag Count"],
    "Without_SYN": ["SYN Flag Count"],
    "Without_CWE": ["CWE Flag Count"],
    "Without_ECE_RST": [
        "ECE Flag Count",
        "RST Flag Count",
    ],
    "Without_ACK_PSH": [
        "ACK Flag Count",
        "PSH Flag Count",
    ],
}


# ---------------------------------------------------------
# Evaluation
# ---------------------------------------------------------

def evaluate_direction(
    source: pd.DataFrame,
    target: pd.DataFrame,
    source_name: str,
    target_name: str,
    controls: list[str],
) -> list[dict]:

    results = []

    y_source = source["target"].to_numpy(dtype=int)
    y_target = target["target"].to_numpy(dtype=int)

    splitter = base.StratifiedShuffleSplit(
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
            f"\n{source_name} -> {target_name}: "
            f"split {split_id}/{base.N_SPLITS}",
            flush=True,
        )

        split_results = {}

        for model_name, removed_flags in ABLATIONS.items():

            remaining_flags = [
                flag
                for flag in base.FLAGS
                if flag not in removed_flags
            ]

            features = controls + remaining_flags

            model = base.make_model(
                base.RANDOM_STATE + split_id
            )

            model.fit(
                X_train_source[features],
                y_train,
            )

            probabilities = model.predict_proba(
                target[features]
            )[:, 1]

            predictions = (
                probabilities >= 0.5
            ).astype(int)

            row = {
                "source": source_name,
                "target": target_name,
                "split": split_id,
                "model": model_name,
                "removed_flags": ";".join(removed_flags),
                "n_features": len(features),
                "n_train": len(train_idx),
                "n_test": len(target),
                "PR_AUC": base.average_precision_score(
                    y_target,
                    probabilities,
                ),
                "ROC_AUC": base.roc_auc_score(
                    y_target,
                    probabilities,
                ),
                "Balanced_Accuracy": (
                    base.balanced_accuracy_score(
                        y_target,
                        predictions,
                    )
                ),
            }

            results.append(row)
            split_results[model_name] = row

            print(
                f"{model_name}: "
                f"PR_AUC={row['PR_AUC']:.6f}, "
                f"ROC_AUC={row['ROC_AUC']:.6f}, "
                f"BA={row['Balanced_Accuracy']:.6f}",
                flush=True,
            )

        baseline = split_results["Baseline_all_flags"]

        for model_name in ABLATIONS:
            if model_name == "Baseline_all_flags":
                continue

            ablated = split_results[model_name]

            delta = {
                "source": source_name,
                "target": target_name,
                "split": split_id,
                "model": f"{model_name}_delta",
                "removed_flags": ablated["removed_flags"],
                "n_features": ablated["n_features"],
                "n_train": len(train_idx),
                "n_test": len(target),
                "PR_AUC": (
                    ablated["PR_AUC"] - baseline["PR_AUC"]
                ),
                "ROC_AUC": (
                    ablated["ROC_AUC"] - baseline["ROC_AUC"]
                ),
                "Balanced_Accuracy": (
                    ablated["Balanced_Accuracy"]
                    - baseline["Balanced_Accuracy"]
                ),
            }

            results.append(delta)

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
        name: base.load_dataset(path, name)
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
            f"Expected 50 control features, found {len(controls)}"
        )

    print(f"\nControl features: {len(controls)}")
    print(f"TCP flags: {len(base.FLAGS)}")
    print(f"Ablation configurations: {len(ABLATIONS)}")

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

    metrics_path = (
        OUTPUT_DIR / "tcp_flags_leave_one_out_metrics.csv"
    )

    summary_path = (
        OUTPUT_DIR / "tcp_flags_leave_one_out_summary.csv"
    )

    results.to_csv(
        metrics_path,
        index=False,
        mode="x",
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
        .agg(["mean", "std", "min", "max"])
        .reset_index()
    )

    summary.to_csv(
        summary_path,
        index=False,
        mode="x",
    )

    print("\n=== LEAVE-ONE-FLAG-OUT SUMMARY ===")
    print(summary.to_string(index=False))

    print(f"\nMetrics saved: {metrics_path}")
    print(f"Summary saved: {summary_path}")


if __name__ == "__main__":
    main()
