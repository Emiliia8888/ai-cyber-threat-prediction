from time import perf_counter

import numpy as np
from sklearn.metrics import roc_auc_score, average_precision_score

from src.prediction.real_data.cic_binary_xgboost_scenario_tuning import (
    TRAIN_FILES,
    VALIDATION_FILES,
    TEST_FILES,
    CANDIDATES,
    make_model,
    find_best_threshold,
)
from src.prediction.real_data.cic_clean_scenario_split import (
    load_files,
    remove_train_overlap,
    convert_to_binary,
)
from src.prediction.real_data.cic_preprocessing import (
    clean_invalid_values,
    split_features_and_target,
    build_preprocessor,
)


def prepare_binary(frame):
    return clean_invalid_values(convert_to_binary(frame.copy()))


def print_probability_summary(name, probabilities, y_true, threshold):
    probabilities = np.asarray(probabilities)
    y_true = np.asarray(y_true).astype(int)

    print("\n" + "=" * 70)
    print(f"SCENARIO: {name}")
    print("=" * 70)
    print(f"Rows: {(len(y_true)):,}")
    print(f"Normal rows: {(y_true == 0).sum():,}")
    print(f"Attack rows: {(y_true == 1).sum():,}")

    if len(np.unique(y_true)) == 2:
        roc_auc = roc_auc_score(y_true, probabilities)
        pr_auc = average_precision_score(y_true, probabilities)
        print(f"ROC-AUC: {roc_auc:.4f}")
        print(f"PR-AUC (Average Precision): {pr_auc:.4f}")
    else:
        print("ROC-AUC / PR-AUC unavailable: scenario contains only one class.")

    for class_value, class_name in [(0, "NORMAL"), (1, "ATTACK")]:
        values = probabilities[y_true == class_value]

        if len(values) == 0:
            print(f"\n{class_name}: no rows")
            continue

        print(f"\n{class_name} probability distribution:")
        for label, q in [
            ("Min", 0.00),
            ("1%", 0.01),
            ("10%", 0.10),
            ("Median", 0.50),
            ("90%", 0.90),
            ("99%", 0.99),
            ("Max", 1.00),
        ]:
            print(f"  {label:>6}: {np.quantile(values, q):.6f}")

    print("\nAttack detection at fixed thresholds:")
    print("Threshold | TP | FN | FP | Precision | Recall")

    for current_threshold in [
        0.01, 0.02, 0.05, 0.10, 0.20, 0.50, 0.77
    ]:
        predicted = probabilities >= current_threshold
        actual_attack = y_true == 1
        actual_normal = y_true == 0

        tp = int((predicted & actual_attack).sum())
        fn = int((~predicted & actual_attack).sum())
        fp = int((predicted & actual_normal).sum())

        precision = tp / (tp + fp) if tp + fp else 0.0
        recall = tp / (tp + fn) if tp + fn else 0.0

        marker = "  <-- selected" if current_threshold == threshold else ""
        print(
            f"{current_threshold:9.2f} | {tp:>6,} | {fn:>6,} | "
            f"{fp:>6,} | {precision:9.4f} | {recall:6.4f}{marker}"
        )


def main():
    print("=" * 70)
    print("CIC BINARY XGBOOST PROBABILITY DIAGNOSTICS")
    print("No existing model artifacts will be modified.")
    print("=" * 70)

    print("\n[1/4] Loading Monday-Wednesday training data...")
    train_raw = load_files(TRAIN_FILES).drop_duplicates().copy()
    validation_raw = load_files(VALIDATION_FILES).drop_duplicates().copy()

    validation_raw = remove_train_overlap(
        train=train_raw,
        test=validation_raw,
    )

    print(f"Training rows: {len(train_raw):,}")
    print(f"Validation rows after overlap removal: {len(validation_raw):,}")

    train_df = prepare_binary(train_raw)
    validation_df = prepare_binary(validation_raw)

    X_train, y_train = split_features_and_target(train_df)
    X_validation, y_validation = split_features_and_target(validation_df)

    preprocessor = build_preprocessor(X_train, scale_numeric=True)
    X_train_processed = preprocessor.fit_transform(X_train)
    X_validation_processed = preprocessor.transform(X_validation)

    scale_pos_weight = (y_train == 0).sum() / (y_train == 1).sum()

    print("\n[2/4] Selecting configuration using Thursday validation...")
    best_candidate = None
    best_score = -1.0

    for candidate in CANDIDATES:
        params = {
            key: value
            for key, value in candidate.items()
            if key != "name"
        }

        print(f"\nTraining candidate: {candidate['name']}")
        started = perf_counter()

        model = make_model(params, scale_pos_weight)
        model.fit(X_train_processed, y_train)

        validation_probabilities = model.predict_proba(
            X_validation_processed
        )[:, 1]

        result = find_best_threshold(
            y_validation,
            validation_probabilities,
        )

        validation_roc_auc = roc_auc_score(
            y_validation,
            validation_probabilities,
        )
        validation_pr_auc = average_precision_score(
            y_validation,
            validation_probabilities,
        )

        print(f"Training time: {perf_counter() - started:.1f} seconds")
        print(f"Validation Macro F1: {result['macro_f1']:.4f}")
        print(f"Validation threshold: {result['threshold']:.2f}")
        print(f"Validation ROC-AUC: {validation_roc_auc:.4f}")
        print(f"Validation PR-AUC (Average Precision): {validation_pr_auc:.4f}")

        if result["macro_f1"] > best_score:
            best_score = result["macro_f1"]
            best_candidate = {
                "name": candidate["name"],
                "params": params,
                "threshold": result["threshold"],
            }

        del model

    print(f"\nSelected candidate: {best_candidate['name']}")
    print(f"Validation Macro F1: {best_score:.4f}")
    print(f"Selected threshold: {best_candidate['threshold']:.2f}")

    print("\n[3/4] Training on Monday-Thursday...")
    full_raw = __import__("pandas").concat(
        [train_raw, validation_raw],
        ignore_index=True,
    )

    full_df = prepare_binary(full_raw)
    X_full, y_full = split_features_and_target(full_df)

    final_preprocessor = build_preprocessor(
        X_full,
        scale_numeric=True,
    )
    X_full_processed = final_preprocessor.fit_transform(X_full)

    final_scale_pos_weight = (
        (y_full == 0).sum() / (y_full == 1).sum()
    )

    final_model = make_model(
        best_candidate["params"],
        final_scale_pos_weight,
    )

    started = perf_counter()
    final_model.fit(X_full_processed, y_full)
    print(f"Final training time: {perf_counter() - started:.1f} seconds")

    print("\n=== TOP 30 FEATURE IMPORTANCES ===")
    importances = final_model.feature_importances_

    try:
        feature_names = final_preprocessor.get_feature_names_out()
        if len(feature_names) != len(importances):
            raise ValueError(
                f"Feature name count ({len(feature_names)}) does not match "
                f"importance count ({len(importances)})."
            )
    except Exception as exc:
        print("Could not obtain transformed feature names:", repr(exc))
        feature_names = [
            f"transformed_feature_{i}"
            for i in range(len(importances))
        ]

    ranked_features = sorted(
        zip(feature_names, importances),
        key=lambda item: item[1],
        reverse=True,
    )

    for rank, (feature_name, importance) in enumerate(
        ranked_features[:30],
        start=1,
    ):
        print(f"{rank:2d}. {str(feature_name):45s} {importance:.6f}")

    print("\n[4/4] Evaluating Friday scenarios...")
    threshold = best_candidate["threshold"]

    for file_path in TEST_FILES:
        file_name = str(file_path)
        lower_name = file_name.lower()

        if "botnet" in lower_name:
            scenario_name = "BOTNET"
        elif "ddos" in lower_name:
            scenario_name = "DDOS"
        elif "portscan" in lower_name or "port_scan" in lower_name:
            scenario_name = "PORTSCAN"
        else:
            scenario_name = file_name

        print(f"\nLoading scenario: {file_name}")
        scenario_raw = load_files([file_path]).drop_duplicates().copy()

        before = len(scenario_raw)
        scenario_raw = remove_train_overlap(
            train=full_raw,
            test=scenario_raw,
        )

        print(f"Rows before overlap removal: {before:,}")
        print(f"Rows after overlap removal: {len(scenario_raw):,}")

        scenario_df = prepare_binary(scenario_raw)
        X_scenario, y_scenario = split_features_and_target(scenario_df)

        X_scenario_processed = final_preprocessor.transform(X_scenario)
        probabilities = final_model.predict_proba(
            X_scenario_processed
        )[:, 1]

        print_probability_summary(
            scenario_name,
            probabilities,
            y_scenario,
            threshold,
        )

    print("\nDiagnostics complete.")
    print("No model artifact was saved or overwritten.")
    print("Friday data was not used to choose the threshold.")


if __name__ == "__main__":
    main()
