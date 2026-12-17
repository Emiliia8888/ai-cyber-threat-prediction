from __future__ import annotations

import numpy as np
import pandas as pd

from sklearn.inspection import permutation_importance
from sklearn.model_selection import StratifiedShuffleSplit

import analyze_tcp_flags_incremental_iat as base


N_REPEATS = 10


def main() -> None:
    base.OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    print("Loading datasets...", flush=True)

    data = {
        name: base.load_dataset(path, name)
        for name, path in base.FILES.items()
    }

    controls_1 = base.get_control_features(
        data["Infil1"], data["Infil2"]
    )
    controls_2 = base.get_control_features(
        data["Infil2"], data["Infil1"]
    )

    controls = sorted(set(controls_1) & set(controls_2))
    features = controls + base.FLAGS

    print(f"Control features: {len(controls)}", flush=True)
    print(f"TCP flags: {len(base.FLAGS)}", flush=True)
    print(f"Total M2 features: {len(features)}", flush=True)
    print(f"Permutation repeats: {N_REPEATS}", flush=True)

    directions = [
        ("Infil1", "Infil2"),
        ("Infil2", "Infil1"),
    ]

    all_rows = []

    for source_name, target_name in directions:
        source = data[source_name]
        target = data[target_name]

        y_source = source["target"].to_numpy(dtype=int)
        y_target = target["target"].to_numpy(dtype=int)

        splitter = StratifiedShuffleSplit(
            n_splits=base.N_SPLITS,
            test_size=base.TEST_SIZE,
            random_state=base.RANDOM_STATE,
        )

        for split_id, (train_idx, _) in enumerate(
            splitter.split(source, y_source),
            start=1,
        ):
            print(
                f"\n{source_name} -> {target_name}: "
                f"split {split_id}/{base.N_SPLITS}",
                flush=True,
            )

            X_train = source.iloc[train_idx][features]
            y_train = y_source[train_idx]
            X_test = target[features]

            model = base.make_model(
                base.RANDOM_STATE + split_id
            )

            model.fit(X_train, y_train)

            print(
                "Calculating permutation importance...",
                flush=True,
            )

            result = permutation_importance(
                estimator=model,
                X=X_test,
                y=y_target,
                scoring="average_precision",
                n_repeats=N_REPEATS,
                random_state=base.RANDOM_STATE + split_id,
                n_jobs=1,
            )

            for index, feature in enumerate(features):
                if feature not in base.FLAGS:
                    continue

                values = result.importances[index]

                row = {
                    "source": source_name,
                    "target": target_name,
                    "split": split_id,
                    "feature": feature,
                    "importance_mean": float(values.mean()),
                    "importance_std": float(values.std(ddof=1)),
                    "n_repeats": N_REPEATS,
                }

                all_rows.append(row)

                print(
                    f"{feature}: "
                    f"PR_AUC decrease="
                    f"{row['importance_mean']:+.6f} "
                    f"(permutation SD="
                    f"{row['importance_std']:.6f})",
                    flush=True,
                )

    results = pd.DataFrame(all_rows)

    detail_path = (
        base.OUTPUT_DIR
        / "tcp_flags_permutation_importance_by_split.csv"
    )

    summary = (
        results.groupby(
            ["source", "target", "feature"]
        )["importance_mean"]
        .agg(["mean", "std", "min", "max"])
        .reset_index()
        .rename(
            columns={
                "mean": "mean_PR_AUC_decrease",
                "std": "std_across_splits",
                "min": "min_across_splits",
                "max": "max_across_splits",
            }
        )
    )

    summary_path = (
        base.OUTPUT_DIR
        / "tcp_flags_permutation_importance_summary.csv"
    )

    results.to_csv(detail_path, index=False)
    summary.to_csv(summary_path, index=False)

    print("\n=== PERMUTATION IMPORTANCE SUMMARY ===")
    print(
        summary.sort_values(
            ["source", "mean_PR_AUC_decrease"],
            ascending=[True, False],
        ).to_string(index=False)
    )

    print(f"\nSaved detailed results: {detail_path}")
    print(f"Saved summary: {summary_path}")


if __name__ == "__main__":
    main()
