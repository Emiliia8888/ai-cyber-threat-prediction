import gc
from pathlib import Path

import numpy as np
import pandas as pd

from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import confusion_matrix
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import LabelEncoder

from src.prediction.real_data.cic_clean_scenario_split import load_files
from src.prediction.real_data.cic_feature_engineering import add_cic_features
from src.prediction.real_data.cic_preprocessing import (
    build_preprocessor,
    clean_invalid_values,
)


FILES = [
    "Benign-Monday-no-metadata.parquet",
    "Bruteforce-Tuesday-no-metadata.parquet",
    "DoS-Wednesday-no-metadata.parquet",
    "Infiltration-Thursday-no-metadata.parquet",
    "WebAttacks-Thursday-no-metadata.parquet",
    "Botnet-Friday-no-metadata.parquet",
    "DDoS-Friday-no-metadata.parquet",
    "Portscan-Friday-no-metadata.parquet",
]

MIN_CLASS_COUNT = 100
N_SPLITS = 5
RANDOM_STATE = 42
N_JOBS = 1
VALIDATION_BATCH_SIZE = 25_000

BF = "Web Attack Brute Force"
XSS = "Web Attack XSS"

OUTPUT_DIR = Path("reports/cic_rf_bf_xss_oof")


def normalize_labels(df):
    result = df.copy()
    result["Label"] = (
        result["Label"]
        .astype(str)
        .str.replace("\uFFFD", " ", regex=False)
        .str.replace(r"\s+", " ", regex=True)
        .str.strip()
    )
    return result


def main(sample_size=None, balanced_cap=None):
    print("Loading CIC-IDS2017...")
    df = load_files(FILES)

    print("Initial rows:", len(df))
    df = normalize_labels(df)
    df = df.drop_duplicates().copy()

    counts = df["Label"].value_counts()
    rare_classes = counts[counts < MIN_CLASS_COUNT].index.tolist()
    df = df[~df["Label"].isin(rare_classes)].copy()

    df = clean_invalid_values(df)
    df = add_cic_features(df)

    X = df.drop(columns=["Label"])
    y = df["Label"]

    from sklearn.model_selection import train_test_split

    source_row_ids = np.arange(len(X), dtype=np.int64)

    (
        X_train,
        X_test,
        y_train,
        y_test,
        source_ids_train,
        source_ids_test,
    ) = train_test_split(
        X,
        y,
        source_row_ids,
        test_size=0.20,
        random_state=42,
        stratify=y,
    )

    # The independent test partition is not used below.
    del (
        X,
        y,
        source_row_ids,
        X_test,
        y_test,
        source_ids_test,
        df,
    )
    gc.collect()

    if sample_size is not None and balanced_cap is not None:
        raise ValueError("Choose either sample_size or balanced_cap, not both.")

    sample_weight_by_class = None
    sampling_summary = None

    if sample_size is not None:
        if sample_size <= 0 or sample_size > len(X_train):
            raise ValueError(
                f"sample_size must be between 1 and {len(X_train)}."
            )
        X_train, X_unused, y_train, y_unused, source_ids_train, ids_unused = (
            train_test_split(
                X_train,
                y_train,
                source_ids_train,
                train_size=sample_size,
                random_state=RANDOM_STATE,
                stratify=y_train,
            )
        )
        del X_unused, y_unused, ids_unused
        gc.collect()
        print("Stratified OOF sample rows:", len(X_train))

    if balanced_cap is not None:
        if balanced_cap <= 0:
            raise ValueError("balanced_cap must be greater than zero.")

        population_counts = y_train.value_counts().sort_index()

        missing_target_classes = [
            label for label in [BF, XSS]
            if label not in population_counts.index
        ]
        if missing_target_classes:
            raise ValueError(
                f"Required class(es) missing from training data: "
                f"{missing_target_classes}"
            )

        min_cap_to_keep_bf_xss = max(
            int(population_counts[BF]),
            int(population_counts[XSS]),
        )
        if balanced_cap < min_cap_to_keep_bf_xss:
            raise ValueError(
                "balanced_cap must be at least "
                f"{min_cap_to_keep_bf_xss} to retain all BF and XSS rows."
            )

        labels_array = y_train.to_numpy()
        rng = np.random.default_rng(RANDOM_STATE)
        sampled_positions = []

        for label, population_count in population_counts.items():
            class_positions = np.flatnonzero(labels_array == label)
            selected_count = min(int(population_count), balanced_cap)

            if selected_count < len(class_positions):
                chosen_positions = rng.choice(
                    class_positions, size=selected_count, replace=False
                )
            else:
                chosen_positions = class_positions

            sampled_positions.extend(chosen_positions.tolist())

        sampled_positions = rng.permutation(
            np.asarray(sampled_positions, dtype=np.int64)
        )
        X_train = X_train.iloc[sampled_positions]
        y_train = y_train.iloc[sampled_positions]
        source_ids_train = source_ids_train[sampled_positions]

        sample_counts = y_train.value_counts().sort_index()
        sample_weight_by_class = {
            label: float(population_counts[label]) / int(sample_counts[label])
            for label in population_counts.index
        }

        sampling_summary = pd.DataFrame({
            "class": population_counts.index,
            "population_count": population_counts.to_numpy(),
            "sample_count": sample_counts.reindex(
                population_counts.index
            ).to_numpy(),
        })
        sampling_summary["evaluation_weight"] = (
            sampling_summary["population_count"]
            / sampling_summary["sample_count"]
        )

        print("Class-capped OOF sample rows:", len(X_train))
        print(sampling_summary.to_string(index=False))

    if balanced_cap is not None:
        output_dir = OUTPUT_DIR.parent / f"{OUTPUT_DIR.name}_balanced_{balanced_cap}"
    elif sample_size is None:
        output_dir = OUTPUT_DIR
    else:
        output_dir = OUTPUT_DIR.parent / f"{OUTPUT_DIR.name}_sample_{sample_size}"

    encoder = LabelEncoder()
    y_train_encoded = encoder.fit_transform(y_train)

    if BF not in encoder.classes_ or XSS not in encoder.classes_:
        raise ValueError("BF or XSS class is missing from training data.")

    bf_code = int(encoder.transform([BF])[0])
    xss_code = int(encoder.transform([XSS])[0])
    n_classes = len(encoder.classes_)

    print("Training rows:", len(X_train))
    print("Features:", X_train.shape[1])
    print("Classes:", n_classes)
    print("BF training rows:", int((y_train == BF).sum()))
    print("XSS training rows:", int((y_train == XSS).sum()))

    splitter = StratifiedKFold(
        n_splits=N_SPLITS,
        shuffle=True,
        random_state=RANDOM_STATE,
    )

    total_cm = np.zeros((n_classes, n_classes), dtype=np.int64)
    weighted_total_cm = np.zeros((n_classes, n_classes), dtype=np.float64)
    oof_parts = []
    if len(np.unique(source_ids_train)) != len(source_ids_train):
        raise RuntimeError("source_ids_train contains duplicate source row IDs.")
    validation_counts = np.zeros(len(X_train), dtype=np.int8)

    for fold, (train_idx, val_idx) in enumerate(
        splitter.split(X_train, y_train_encoded),
        start=1,
    ):
        validation_counts[val_idx] += 1
        print(f"\nFold {fold}/{N_SPLITS}")

        X_fold_train = X_train.iloc[train_idx]
        y_fold_train = y_train_encoded[train_idx]
        y_fold_val = y_train_encoded[val_idx]

        preprocessor = build_preprocessor(
            X_fold_train,
            scale_numeric=True,
        )

        X_fold_train_processed = preprocessor.fit_transform(
            X_fold_train
        )

        del X_fold_train
        gc.collect()

        model = RandomForestClassifier(
            n_estimators=200,
            max_depth=None,
            class_weight="balanced",
            n_jobs=N_JOBS,
            random_state=42,
        )

        model.fit(X_fold_train_processed, y_fold_train)

        del X_fold_train_processed
        gc.collect()

        fold_related_rows = 0

        for batch_start in range(
            0,
            len(val_idx),
            VALIDATION_BATCH_SIZE,
        ):
            batch_positions = val_idx[
                batch_start:batch_start + VALIDATION_BATCH_SIZE
            ]
            y_batch = y_fold_val[
                batch_start:batch_start + VALIDATION_BATCH_SIZE
            ]

            X_batch = X_train.iloc[batch_positions]
            X_batch_processed = preprocessor.transform(X_batch)

            probabilities = model.predict_proba(X_batch_processed)
            predicted_codes = model.classes_[
                np.argmax(probabilities, axis=1)
            ]

            if sample_weight_by_class is None:
                batch_sample_weights = None
            else:
                batch_sample_weights = (
                    y_train.iloc[batch_positions]
                    .map(sample_weight_by_class)
                    .to_numpy(dtype=np.float64)
                )

            total_cm += confusion_matrix(
                y_batch,
                predicted_codes,
                labels=np.arange(n_classes),
            )
            weighted_total_cm += confusion_matrix(
                y_batch,
                predicted_codes,
                labels=np.arange(n_classes),
                sample_weight=batch_sample_weights,
            )

            # Keep every actual BF/XSS row and every false positive
            # predicted as BF/XSS, so precision remains computable.
            keep = (
                np.isin(y_batch, [bf_code, xss_code])
                | np.isin(predicted_codes, [bf_code, xss_code])
            )

            if keep.any():
                batch_source_ids = source_ids_train[
                    batch_positions
                ]

                oof_parts.append(
                    pd.DataFrame(
                        {
                            "source_row_id": batch_source_ids[keep],
                            "fold": fold,
                            "true_label": encoder.inverse_transform(
                                y_batch[keep]
                            ),
                            "predicted_label": encoder.inverse_transform(
                                predicted_codes[keep]
                            ),
                            "p_bf": probabilities[keep, bf_code],
                            "p_xss": probabilities[keep, xss_code],
                            "evaluation_weight": (
                                np.ones(int(keep.sum()), dtype=np.float64)
                                if batch_sample_weights is None
                                else batch_sample_weights[keep]
                            ),
                        }
                    )
                )
                fold_related_rows += int(keep.sum())

            del (
                X_batch,
                X_batch_processed,
                probabilities,
                predicted_codes,
            )

        print("BF/XSS-related validation rows:", fold_related_rows)

        del model, preprocessor
        gc.collect()

    if not np.all(validation_counts == 1):
        unique_counts, count_frequencies = np.unique(
            validation_counts,
            return_counts=True,
        )
        coverage_summary = dict(
            zip(unique_counts.tolist(), count_frequencies.tolist())
        )
        raise RuntimeError(
            "OOF validation coverage must be exactly once per training row; "
            f"observed coverage counts: {coverage_summary}"
        )

    print(
        "OOF validation coverage: PASS "
        f"({len(validation_counts)} rows covered exactly once)"
        )

    output_dir.mkdir(parents=True, exist_ok=False)

    oof = pd.concat(oof_parts, ignore_index=True)
    oof.to_csv(
        output_dir / "bf_xss_oof_predictions.csv",
        index=False,
        mode="x",
    )

    cm_df = pd.DataFrame(
        weighted_total_cm,
        index=encoder.classes_,
        columns=encoder.classes_,
    )
    cm_df.to_csv(output_dir / "oof_confusion_matrix.csv", mode="x")

    sample_cm_df = pd.DataFrame(
        total_cm,
        index=encoder.classes_,
        columns=encoder.classes_,
    )
    sample_cm_df.to_csv(output_dir / "oof_confusion_matrix_sample.csv", mode="x")

    if sampling_summary is not None:
        sampling_summary.to_csv(
            output_dir / "class_sampling_summary.csv",
            index=False,
            mode="x",
        )

    metrics = []
    for label in [BF, XSS]:
        i = int(encoder.transform([label])[0])
        tp = float(weighted_total_cm[i, i])
        fp = float(weighted_total_cm[:, i].sum() - tp)
        fn = float(weighted_total_cm[i, :].sum() - tp)
        sample_tp = int(total_cm[i, i])
        sample_fp = int(total_cm[:, i].sum() - sample_tp)
        sample_fn = int(total_cm[i, :].sum() - sample_tp)

        precision = tp / (tp + fp) if tp + fp else 0.0
        recall = tp / (tp + fn) if tp + fn else 0.0
        f1 = (
            2 * precision * recall / (precision + recall)
            if precision + recall
            else 0.0
        )

        metrics.append(
            {
                "class": label,
                "tp": tp,
                "fp": fp,
                "fn": fn,
                "sample_tp": sample_tp,
                "sample_fp": sample_fp,
                "sample_fn": sample_fn,
                "precision": precision,
                "recall": recall,
                "f1": f1,
            }
        )

    pd.DataFrame(metrics).to_csv(
        output_dir / "bf_xss_oof_metrics.csv",
        index=False,
        mode="x",
    )

    print("\nOOF completed.")
    print("BF/XSS OOF rows:", len(oof))

    bf_to_xss = (
        (oof["true_label"] == BF)
        & (oof["predicted_label"] == XSS)
    )
    xss_to_bf = (
        (oof["true_label"] == XSS)
        & (oof["predicted_label"] == BF)
    )

    print("BF -> XSS (sample rows):", int(bf_to_xss.sum()))
    print(
        "BF -> XSS (weighted estimate):",
        f"{oof.loc[bf_to_xss, 'evaluation_weight'].sum():.3f}",
    )
    print("XSS -> BF (sample rows):", int(xss_to_bf.sum()))
    print(
        "XSS -> BF (weighted estimate):",
        f"{oof.loc[xss_to_bf, 'evaluation_weight'].sum():.3f}",
    )
    print("Outputs:", output_dir)


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="BF/XSS out-of-fold diagnostic")
    run_group = parser.add_mutually_exclusive_group()
    run_group.add_argument("--run-oof", action="store_true")
    run_group.add_argument("--run-sample-oof", action="store_true")
    run_group.add_argument("--run-balanced-oof", action="store_true")
    parser.add_argument("--sample-size", type=int, default=200_000)
    parser.add_argument(
        "--max-per-class",
        type=int,
        default=25_000,
        help="Maximum rows per class; all BF and XSS rows must be retained.",
    )
    args = parser.parse_args()

    if args.run_oof:
        main()
    elif args.run_sample_oof:
        main(sample_size=args.sample_size)
    elif args.run_balanced_oof:
        main(balanced_cap=args.max_per_class)
    else:
        print("OOF training is disabled by default.")
        print("Use --run-sample-oof for the stratified training-only sample.")
        print("Use --run-balanced-oof for the class-capped training-only sample.")
        print("Use --run-oof only for the full training partition.")
