from time import perf_counter

import numpy as np
import pandas as pd
from sklearn.metrics import f1_score, precision_score, recall_score

from src.prediction.real_data.cic_clean_scenario_split import (
    load_files,
    normalize_labels,
    remove_train_overlap,
    convert_to_binary,
)
from src.prediction.real_data.cic_preprocessing import (
    clean_invalid_values,
    split_features_and_target,
    build_preprocessor,
)
from src.prediction.real_data.cic_binary_xgboost_scenario_tuning import (
    TRAIN_FILES,
    VALIDATION_FILES,
    CANDIDATES,
    THRESHOLDS,
    make_model,
    find_best_threshold,
)


def main():
    print("=" * 72)
    print("THURSDAY VALIDATION: PER-SCENARIO PROBABILITY DIAGNOSTICS")
    print("Friday test data will not be loaded.")
    print("No model artifacts will be saved or overwritten.")
    print("=" * 72)

    print("\n[1/4] Loading training data...", flush=True)

    training_files = [
        "Benign-Monday-no-metadata.parquet",
        "Bruteforce-Tuesday-no-metadata.parquet",
        "DoS-Wednesday-no-metadata.parquet",
    ]
    train_raw = normalize_labels(
        load_files(training_files)
    ).drop_duplicates()
    train_df = clean_invalid_values(convert_to_binary(train_raw.copy()))
    X_train, y_train = split_features_and_target(train_df)

    print(f"Raw training rows: {len(train_raw):,}")
    print(f"Training benign: {(y_train == 0).sum():,}")
    print(f"Training attack: {(y_train == 1).sum():,}")

    print("\n[2/4] Loading Thursday scenarios...", flush=True)

    scenarios = {}

    for filename in VALIDATION_FILES:
        print(f"\nLoading: {filename}", flush=True)

        raw = normalize_labels(load_files([filename])).drop_duplicates()
        original_count = len(raw)

        filtered = remove_train_overlap(train=train_raw, test=raw)
        print(f"Rows before overlap removal: {original_count:,}")
        print(f"Rows removed: {original_count - len(filtered):,}")

        df = clean_invalid_values(convert_to_binary(filtered.copy()))
        X, y = split_features_and_target(df)
        scenarios[filename] = (X, y)

        print(f"Rows retained: {len(df):,}")
        print(f"Benign: {(y == 0).sum():,}")
        print(f"Attack: {(y == 1).sum():,}")

    print("\n[3/4] Preparing features...", flush=True)

    preprocessor = build_preprocessor(X_train, scale_numeric=True)
    X_train_processed = preprocessor.fit_transform(X_train)

    processed = {
        filename: (preprocessor.transform(X), y)
        for filename, (X, y) in scenarios.items()
    }

    combined_y = pd.concat(
        [y for _, y in processed.values()],
        ignore_index=True,
    )

    scale_pos_weight = (y_train == 0).sum() / (y_train == 1).sum()

    best = None
    best_score = -1.0

    print("\nSelecting candidate using Thursday validation...", flush=True)

    for candidate in CANDIDATES:
        params = {
            key: value
            for key, value in candidate.items()
            if key != "name"
        }

        start = perf_counter()
        model = make_model(params, scale_pos_weight)
        model.fit(X_train_processed, y_train)

        scenario_probabilities = [
            model.predict_proba(X_val)[:, 1]
            for X_val, _ in processed.values()
        ]
        combined_probabilities = np.concatenate(scenario_probabilities)

        result = find_best_threshold(combined_y, combined_probabilities)

        print(
            f"{candidate['name']}: Macro F1={result['macro_f1']:.4f}, "
            f"threshold={result['threshold']:.2f}, "
            f"time={perf_counter() - start:.1f}s",
            flush=True,
        )

        if result["macro_f1"] > best_score:
            best_score = result["macro_f1"]
            best = {
                "name": candidate["name"],
                "params": params,
                "threshold": result["threshold"],
            }

        del model

    print("\nSelected candidate:", best["name"])
    print("Combined Thursday threshold:", best["threshold"])
    print(f"Combined Thursday Macro F1: {best_score:.4f}")

    print("\n[4/4] Per-scenario probability diagnostics...", flush=True)

    model = make_model(best["params"], scale_pos_weight)
    model.fit(X_train_processed, y_train)

    print("\\n" + "=" * 72)
    print("TOP 25 MODEL FEATURES")
    print("=" * 72)

    importances = model.feature_importances_
    try:
        feature_names = preprocessor.get_feature_names_out()
    except Exception:
        feature_names = [
            f"feature_{i}" for i in range(len(importances))
        ]

    if len(feature_names) != len(importances):
        feature_names = [
            f"feature_{i}" for i in range(len(importances))
        ]

    top_indices = np.argsort(importances)[::-1][:25]
    for rank, idx in enumerate(top_indices, start=1):
        print(
            f"{rank:2}. {feature_names[idx]}: "
            f"{importances[idx]:.6f}"
        )

    print("\\n" + "=" * 72)
    print("FEATURE COMPARISON: MISSED INFILTRATION ATTACKS")
    print("=" * 72)

    infiltration_file = next(
        name for name in scenarios
        if "Infiltration" in name
    )
    X_infiltration, y_infiltration = scenarios[infiltration_file]
    X_infiltration_processed, _ = processed[infiltration_file]

    infiltration_probabilities = model.predict_proba(
        X_infiltration_processed
    )[:, 1]
    y_infiltration_array = np.asarray(y_infiltration)

    missed_mask = (
        (y_infiltration_array == 1)
        & (infiltration_probabilities < best["threshold"])
    )
    detected_mask = (
        (y_infiltration_array == 1)
        & (infiltration_probabilities >= best["threshold"])
    )
    benign_mask = y_infiltration_array == 0

    top_feature_names = []
    for idx in np.argsort(importances)[::-1]:
        name = str(feature_names[idx])
        if name.startswith("numeric__"):
            name = name[len("numeric__"):]
        if name in X_train.columns and name not in top_feature_names:
            top_feature_names.append(name)
        if len(top_feature_names) == 6:
            break

    print(f"Selected threshold: {best['threshold']:.2f}")
    print(f"Missed Infiltration attacks: {int(missed_mask.sum())}")
    print(f"Detected Infiltration attacks: {int(detected_mask.sum())}")
    print("Values shown as median [P10, P90].")

    print("\\nAll Infiltration attack rows, sorted by predicted probability:")
    attack_positions = np.flatnonzero(y_infiltration_array == 1)
    attack_table = X_infiltration.iloc[attack_positions][
        top_feature_names
    ].copy()
    attack_table.insert(
        0, "probability", infiltration_probabilities[attack_positions]
    )
    attack_table["prediction_at_threshold"] = (
        infiltration_probabilities[attack_positions] >= best["threshold"]
    ).astype(int)
    print(
        attack_table.sort_values("probability").to_string(
            index=False, max_rows=50
        )
    )

    groups = [
        ("Training benign", X_train, np.asarray(y_train) == 0),
        ("Training attacks", X_train, np.asarray(y_train) == 1),
        ("Thursday benign", X_infiltration, benign_mask),
        ("Missed Infiltration", X_infiltration, missed_mask),
        ("Detected Infiltration", X_infiltration, detected_mask),
    ]

    for feature in top_feature_names:
        print(f"\\nFeature: {feature}")
        for group_name, frame, mask in groups:
            values = pd.to_numeric(
                frame.loc[mask, feature], errors="coerce"
            ).replace([np.inf, -np.inf], np.nan).dropna()

            if values.empty:
                print(f"  {group_name}: no valid values")
                continue

            p10, median, p90 = values.quantile(
                [0.10, 0.50, 0.90]
            ).to_numpy()

            print(
                f"  {group_name} (n={len(values):,}): "
                f"{median:.6g} [{p10:.6g}, {p90:.6g}]"
            )

    print("\\nEnd of feature comparison.")
    print("This is descriptive analysis, not a causal explanation.")

    for filename, (X_val, y_val) in processed.items():
        probabilities = model.predict_proba(X_val)[:, 1]

        # Diagnose repeated probability values and their class composition.
        unique_probs, counts = np.unique(
            probabilities, return_counts=True
        )
        print(f"Unique probability values: {len(unique_probs):,}")
        print(
            "Largest probability group: "
            f"{counts.max():,} rows at "
            f"{unique_probs[counts.argmax()]:.6f}"
        )

        print("\\nMost frequent probability values:")
        top_indices = np.argsort(counts)[::-1][:10]
        for idx in top_indices:
            value = unique_probs[idx]
            mask = probabilities == value
            attacks = int(np.asarray(y_val)[mask].sum())
            benign = int(mask.sum() - attacks)
            print(
                f"  p={value:.6f}: total={int(counts[idx]):,}, "
                f"attacks={attacks:,}, benign={benign:,}"
            )

        attack_mask = np.asarray(y_val) == 1
        missed_mask = attack_mask & (probabilities < best["threshold"])
        print(
            f"Attacks below selected threshold "
            f"({best['threshold']:.2f}): {int(missed_mask.sum()):,}"
        )

        if missed_mask.any():
            missed_probs = probabilities[missed_mask]
            print(
                "Missed-attack probability range: "
                f"{missed_probs.min():.6f}–{missed_probs.max():.6f}"
            )
            print(
                "Missed-attack probability quantiles "
                "(min, median, max): "
                + " | ".join(
                    f"{v:.6f}"
                    for v in np.quantile(missed_probs, [0, 0.5, 1])
                )
            )
        y_array = np.asarray(y_val)

        print("\n" + "=" * 72)
        print(f"SCENARIO: {filename}")
        print("=" * 72)
        print(f"Rows: {len(y_val):,}")
        print(f"Benign: {(y_array == 0).sum():,}")
        print(f"Attack: {(y_array == 1).sum():,}")

        for label_name, label_value in [("Benign", 0), ("Attack", 1)]:
            scores = probabilities[y_array == label_value]
            print(f"\n{label_name} probability distribution:")

            if len(scores) == 0:
                print("No samples.")
                continue

            quantiles = np.quantile(
                scores,
                [0, 0.10, 0.25, 0.50, 0.75, 0.90, 0.99, 1],
            )
            print("Min | P10 | P25 | Median | P75 | P90 | P99 | Max")
            print(" | ".join(f"{v:.6f}" for v in quantiles))

        print("\nThreshold | Macro F1 | Precision | Recall | TP | FN | FP")

        for threshold in THRESHOLDS:
            predictions = (probabilities >= threshold).astype(int)

            tp = int(((predictions == 1) & (y_array == 1)).sum())
            fn = int(((predictions == 0) & (y_array == 1)).sum())
            fp = int(((predictions == 1) & (y_array == 0)).sum())

            macro_f1 = f1_score(
                y_array, predictions, average="macro", zero_division=0
            )
            precision = precision_score(
                y_array, predictions, zero_division=0
            )
            recall = recall_score(
                y_array, predictions, zero_division=0
            )

            marker = " <-- combined threshold" if threshold == best["threshold"] else ""

            print(
                f"{threshold:9.2f} | {macro_f1:8.4f} | "
                f"{precision:9.4f} | {recall:6.4f} | "
                f"{tp:7,} | {fn:7,} | {fp:7,}{marker}"
            )

    print("\nDiagnostics complete.")
    print("No Friday data was loaded.")
    print("No model artifact was saved or overwritten.")


if __name__ == "__main__":
    main()
