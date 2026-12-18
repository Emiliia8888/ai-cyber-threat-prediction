from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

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
from sklearn.model_selection import GroupShuffleSplit

from xgboost import XGBClassifier
from catboost import CatBoostClassifier


DATA_DIR = Path.home() / "Desktop" / "CSE-CIC-IDS2018"
OUTPUT_DIR = Path("reports/behavior_relabeling_v2")
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

FILES = {
    "Infil1": DATA_DIR / "Infil1-Wednesday-28-02-2018_TrafficForML_CICFlowMeter.parquet",
    "Infil2": DATA_DIR / "Infil2-Thursday-01-03-2018_TrafficForML_CICFlowMeter.parquet",
}

SAMPLE_PER_CLASS = 20_000
N_SPLITS = 5
RANDOM_STATE = 42

EXCLUDED_COLUMNS = {
    "Protocol", "Label", "target", "scenario", "role",
    "timestamp", "Timestamp", "Flow ID",
}


def get_common_numeric_features(paths, protocol):
    """Get a deterministic common numeric schema from Parquet metadata."""

    schemas = [
        pq.read_schema(path)
        for path in paths
    ]

    if len(schemas) != 2:
        raise ValueError(
            "Exactly two Parquet schemas are required to determine "
            "the common transfer feature set."
        )

    common_columns = (
        set(schemas[0].names)
        .intersection(schemas[1].names)
    )

    numeric_features = []

    for column in sorted(common_columns):
        if column in EXCLUDED_COLUMNS:
            continue

        types = [
            schema.field(column).type
            for schema in schemas
        ]

        if all(
            pa.types.is_integer(dtype)
            or pa.types.is_floating(dtype)
            for dtype in types
        ):
            numeric_features.append(column)

    if not numeric_features:
        raise ValueError(
            f"No common numeric features found for protocol {protocol}."
        )

    return numeric_features


def safe_divide(a, b):
    """Division that handles zero denominators and invalid values."""

    a = np.asarray(a, dtype=float)
    b = np.asarray(b, dtype=float)

    result = np.divide(
        a,
        b,
        out=np.full_like(a, np.nan, dtype=float),
        where=np.abs(b) > 1e-12,
    )

    result[~np.isfinite(result)] = np.nan
    return result


def add_engineered_features(X):
    """Create additional flow-behavior features without using labels."""

    X = X.copy()

    # Packet count ratios and asymmetry
    if {"Total Fwd Packets", "Total Backward Packets"}.issubset(X.columns):
        fwd = X["Total Fwd Packets"].to_numpy(dtype=float)
        bwd = X["Total Backward Packets"].to_numpy(dtype=float)

        X["FE_packet_count_ratio"] = safe_divide(fwd, bwd + 1)
        X["FE_packet_count_asymmetry"] = safe_divide(
            fwd - bwd, fwd + bwd
        )

    # Packet byte volume ratios and asymmetry
    if {
        "Total Length of Fwd Packets",
        "Total Length of Bwd Packets",
    }.issubset(X.columns):
        fwd_bytes = X["Total Length of Fwd Packets"].to_numpy(dtype=float)
        bwd_bytes = X["Total Length of Bwd Packets"].to_numpy(dtype=float)

        X["FE_byte_ratio"] = safe_divide(fwd_bytes, bwd_bytes + 1)
        X["FE_byte_asymmetry"] = safe_divide(
            fwd_bytes - bwd_bytes,
            fwd_bytes + bwd_bytes,
        )

    # Average packet size in both directions
    if {
        "Total Length of Fwd Packets",
        "Total Fwd Packets",
    }.issubset(X.columns):
        X["FE_fwd_avg_packet_size"] = safe_divide(
            X["Total Length of Fwd Packets"],
            X["Total Fwd Packets"],
        )

    if {
        "Total Length of Bwd Packets",
        "Total Backward Packets",
    }.issubset(X.columns):
        X["FE_bwd_avg_packet_size"] = safe_divide(
            X["Total Length of Bwd Packets"],
            X["Total Backward Packets"],
        )

    # Directional packet length comparison
    if {
        "Fwd Packet Length Mean",
        "Bwd Packet Length Mean",
    }.issubset(X.columns):
        fwd_mean = X["Fwd Packet Length Mean"].to_numpy(dtype=float)
        bwd_mean = X["Bwd Packet Length Mean"].to_numpy(dtype=float)

        X["FE_packet_length_ratio"] = safe_divide(
            fwd_mean, bwd_mean + 1
        )
        X["FE_packet_length_asymmetry"] = safe_divide(
            fwd_mean - bwd_mean,
            fwd_mean + bwd_mean,
        )

    # Directional packet rate comparison
    if {
        "Fwd Packets/s",
        "Bwd Packets/s",
    }.issubset(X.columns):
        fwd_rate = X["Fwd Packets/s"].to_numpy(dtype=float)
        bwd_rate = X["Bwd Packets/s"].to_numpy(dtype=float)

        X["FE_packet_rate_ratio"] = safe_divide(
            fwd_rate, bwd_rate + 1e-6
        )
        X["FE_packet_rate_asymmetry"] = safe_divide(
            fwd_rate - bwd_rate,
            fwd_rate + bwd_rate,
        )

    # Flow throughput consistency
    if {
        "Flow Bytes/s",
        "Flow Packets/s",
    }.issubset(X.columns):
        X["FE_bytes_per_packet"] = safe_divide(
            X["Flow Bytes/s"],
            X["Flow Packets/s"],
        )

    # Inter-arrival-time comparisons
    if {
        "Fwd IAT Mean",
        "Bwd IAT Mean",
    }.issubset(X.columns):
        fwd_iat = X["Fwd IAT Mean"].to_numpy(dtype=float)
        bwd_iat = X["Bwd IAT Mean"].to_numpy(dtype=float)

        X["FE_iat_mean_ratio"] = safe_divide(
            fwd_iat, bwd_iat + 1e-6
        )
        X["FE_iat_mean_asymmetry"] = safe_divide(
            fwd_iat - bwd_iat,
            fwd_iat + bwd_iat,
        )

    # Active/Idle behavior
    if {"Active Mean", "Idle Mean"}.issubset(X.columns):
        active = X["Active Mean"].to_numpy(dtype=float)
        idle = X["Idle Mean"].to_numpy(dtype=float)

        X["FE_active_idle_ratio"] = safe_divide(
            active, idle + 1
        )
        X["FE_active_idle_asymmetry"] = safe_divide(
            active - idle, active + idle
        )

    # Flow duration versus packet count
    if {
        "Flow Duration",
        "Total Fwd Packets",
        "Total Backward Packets",
    }.issubset(X.columns):
        duration = X["Flow Duration"].to_numpy(dtype=float)
        total_packets = (
            X["Total Fwd Packets"].to_numpy(dtype=float)
            + X["Total Backward Packets"].to_numpy(dtype=float)
        )

        X["FE_packets_per_duration"] = safe_divide(
            total_packets, duration
        )

    # Remove infinities; imputation will be fitted on training data only.
    X = X.replace([np.inf, -np.inf], np.nan)

    return X


def load_transfer_scenario(path, features, protocol):
    """
    Load a protocol-specific sample using a shared feature schema.

    The feature list must be determined from the source and target
    Parquet metadata before calling this function.
    """

    df = pd.read_parquet(path)

    labels = df["Label"].astype(str).str.strip().str.lower()

    protocol_mask = df["Protocol"].eq(protocol)
    df = df.loc[protocol_mask].copy()
    labels = labels.loc[df.index]

    df["target"] = labels.map({
        "benign": 0,
        "infilteration": 1,
        "infiltration": 1,
    })

    df = df.loc[df["target"].notna()].copy()
    df["target"] = df["target"].astype(int)

    missing_features = [
        column
        for column in features
        if column not in df.columns
    ]

    if missing_features:
        raise ValueError(
            f"{path.name}: missing shared features: {missing_features}"
        )

    class_groups = [
        group.sample(
            n=min(len(group), SAMPLE_PER_CLASS),
            random_state=RANDOM_STATE,
        )
        for _, group in df.groupby("target")
    ]

    if not class_groups:
        raise ValueError(
            f"{path.name}: no labelled rows found for protocol {protocol}."
        )

    sampled = pd.concat(
        class_groups,
        ignore_index=True,
    )

    X_base = sampled[features].replace(
        [np.inf, -np.inf],
        np.nan,
    )

    X_engineered = add_engineered_features(X_base)

    y = sampled["target"].to_numpy()

    return X_base, X_engineered, y



def load_transfer_pair(
    source_path,
    target_path,
    features,
    protocol,
    random_state=RANDOM_STATE,
):
    """
    Load a source-target pair, remove exact feature-vector overlaps
    from the source before sampling, and return both sampled datasets.

    Target rows are never removed. A source row is removed if its
    complete shared numeric feature vector occurs at least once
    in the target dataset.
    """

    def load_protocol_rows(path):
        df = pd.read_parquet(path)

        missing_features = [
            column for column in features if column not in df.columns
        ]
        if missing_features:
            raise ValueError(
                f"{path.name}: missing shared features: {missing_features}"
            )

        labels = df["Label"].astype(str).str.strip().str.lower()
        protocol_mask = df["Protocol"].eq(protocol)

        df = df.loc[protocol_mask].copy()
        labels = labels.loc[df.index]

        df["target"] = labels.map({
            "benign": 0,
            "infilteration": 1,
            "infiltration": 1,
        })

        df = df.loc[df["target"].notna()].copy()
        df["target"] = df["target"].astype(int)

        present_classes = set(df["target"].unique())
        if present_classes != {0, 1}:
            raise ValueError(
                f"{path.name}: expected both labelled classes for "
                f"protocol {protocol}, found {sorted(present_classes)}."
            )

        return df

    source_df = load_protocol_rows(source_path)
    target_df = load_protocol_rows(target_path)

    # Normalize each shared numeric column to one common dtype
    # before matching source and target vectors.
    for column in features:
        source_values = source_df[column].to_numpy()
        target_values = target_df[column].to_numpy()

        common_dtype = np.result_type(
            source_values.dtype,
            target_values.dtype,
        )

        if np.issubdtype(common_dtype, np.floating):
            max_exact_integer = 1 << (np.finfo(common_dtype).nmant + 1)

            for values in (source_values, target_values):
                if np.issubdtype(values.dtype, np.signedinteger):
                    unsafe = (
                        np.any(values > max_exact_integer)
                        or np.any(values < -max_exact_integer)
                    )
                elif np.issubdtype(values.dtype, np.unsignedinteger):
                    unsafe = np.any(values > max_exact_integer)
                else:
                    unsafe = False

                if unsafe:
                    raise ValueError(
                        f"{column}: integer values exceed the exact "
                        f"representation range of {common_dtype}; "
                        "refusing potentially lossy overlap matching."
                    )

        source_df[column] = source_df[column].astype(common_dtype)
        target_df[column] = target_df[column].astype(common_dtype)

    # A distinct target vector is sufficient: every matching source
    # occurrence must be removed, not just one occurrence per vector.
    target_vectors = target_df.loc[:, features].drop_duplicates().copy()
    target_vectors["_overlap_marker"] = True

    source_keys = source_df.loc[:, features].copy()
    source_keys["_source_position"] = np.arange(len(source_keys))

    matched = source_keys.merge(
        target_vectors,
        on=features,
        how="left",
        sort=False,
        validate="many_to_one",
    )

    matched = matched.sort_values("_source_position")
    overlap_mask = (
        matched["_overlap_marker"]
        .fillna(False)
        .to_numpy(dtype=bool)
    )

    if len(overlap_mask) != len(source_df):
        raise RuntimeError(
            "Overlap matching changed the number of source rows."
        )

    removed_overlap_count = int(overlap_mask.sum())
    source_df = source_df.iloc[~overlap_mask].copy()

    def sample_classes(df, path):
        groups = []
        for class_value in (0, 1):
            group = df.loc[df["target"].eq(class_value)]
            if group.empty:
                raise ValueError(
                    f"{path.name}: class {class_value} has no rows "
                    "after source-target overlap filtering."
                )

            groups.append(
                group.sample(
                    n=min(len(group), SAMPLE_PER_CLASS),
                    random_state=random_state,
                )
            )

        return pd.concat(groups, ignore_index=True)

    source_sampled = sample_classes(source_df, source_path)
    target_sampled = sample_classes(target_df, target_path)

    X_source = source_sampled.loc[:, features].replace(
        [np.inf, -np.inf], np.nan
    )
    X_target = target_sampled.loc[:, features].replace(
        [np.inf, -np.inf], np.nan
    )

    X_source_engineered = add_engineered_features(X_source)
    X_target_engineered = add_engineered_features(X_target)

    y_source = source_sampled["target"].to_numpy()
    y_target = target_sampled["target"].to_numpy()

    return (
        X_source,
        X_source_engineered,
        y_source,
        X_target,
        X_target_engineered,
        y_target,
        removed_overlap_count,
    )

def load_scenario(path):
    df = pd.read_parquet(path)

    labels = df["Label"].astype(str).str.strip().str.lower()

    udp_mask = df["Protocol"].eq(17)
    df = df.loc[udp_mask].copy()
    labels = labels.loc[df.index]

    df["target"] = labels.map({
        "benign": 0,
        "infilteration": 1,
        "infiltration": 1,
    })

    df = df.loc[df["target"].notna()].copy()
    df["target"] = df["target"].astype(int)

    numeric_columns = [
        col for col in df.select_dtypes(include=np.number).columns
        if col not in EXCLUDED_COLUMNS
    ]

    sampled = pd.concat(
        [
            group.sample(
                n=min(len(group), SAMPLE_PER_CLASS),
                random_state=RANDOM_STATE,
            )
            for _, group in df.groupby("target")
        ],
        ignore_index=True,
    )

    X_base = sampled[numeric_columns].replace(
        [np.inf, -np.inf], np.nan
    )

    X_engineered = add_engineered_features(X_base)

    y = sampled["target"].to_numpy()

    # Grouping is based on original features, before engineering.
    groups = pd.util.hash_pandas_object(
        X_base, index=False
    ).to_numpy()

    return X_base, X_engineered, y, groups


def build_models():
    return {
        "XGBoost": XGBClassifier(
            n_estimators=250,
            max_depth=5,
            learning_rate=0.05,
            subsample=0.8,
            colsample_bytree=0.8,
            min_child_weight=3,
            objective="binary:logistic",
            eval_metric="logloss",
            random_state=RANDOM_STATE,
            n_jobs=4,
            tree_method="hist",
        ),

        "CatBoost": CatBoostClassifier(
            iterations=500,
            depth=6,
            learning_rate=0.05,
            loss_function="Logloss",
            eval_metric="AUC",
            random_seed=RANDOM_STATE,
            verbose=False,
            allow_writing_files=False,
            thread_count=4,
            l2_leaf_reg=5,
        ),
    }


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
        "fpr": fp / (fp + tn) if (fp + tn) else np.nan,
        "roc_auc": roc_auc_score(y_true, probabilities),
        "pr_auc": average_precision_score(y_true, probabilities),
        "tn": tn,
        "fp": fp,
        "fn": fn,
        "tp": tp,
    }


def main():
    all_results = []

    for scenario, path in FILES.items():
        print(f"\n{'=' * 75}")
        print(f"SCENARIO: {scenario}")
        print(f"{'=' * 75}")

        X_base, X_engineered, y, groups = load_scenario(path)

        print(f"Rows: {len(X_base):,}")
        print(f"Baseline features: {X_base.shape[1]}")
        print(f"Engineered features: {X_engineered.shape[1]}")
        print(f"New features: {X_engineered.shape[1] - X_base.shape[1]}")

        splitter = GroupShuffleSplit(
            n_splits=N_SPLITS,
            test_size=0.20,
            random_state=RANDOM_STATE,
        )

        splits = list(splitter.split(X_base, y, groups))

        for split_number, (train_idx, val_idx) in enumerate(
            splits, start=1
        ):
            y_train = y[train_idx]
            y_val = y[val_idx]

            print(
                f"\nSplit {split_number}/{N_SPLITS}: "
                f"train={len(train_idx):,}, "
                f"validation={len(val_idx):,}"
            )

            for feature_set_name, X in [
                ("Baseline_76", X_base),
                ("Engineered", X_engineered),
            ]:
                X_train = X.iloc[train_idx]
                X_val = X.iloc[val_idx]

                imputer = SimpleImputer(
                    strategy="median",
                    keep_empty_features=True,
                )

                X_train_imp = imputer.fit_transform(X_train)
                X_val_imp = imputer.transform(X_val)

                for model_name, model in build_models().items():
                    print(
                        f"  {feature_set_name} | {model_name}",
                        flush=True,
                    )

                    model.fit(X_train_imp, y_train)

                    probabilities = model.predict_proba(
                        X_val_imp
                    )[:, 1]

                    metrics = calculate_metrics(
                        y_val, probabilities
                    )

                    all_results.append({
                        "scenario": scenario,
                        "split": split_number,
                        "feature_set": feature_set_name,
                        "model": model_name,
                        **metrics,
                    })

                    print(
                        f"    AUC={metrics['roc_auc']:.4f} | "
                        f"AP={metrics['pr_auc']:.4f} | "
                        f"F1={metrics['f1']:.4f} | "
                        f"Recall={metrics['recall']:.4f} | "
                        f"FPR={metrics['fpr']:.4f}"
                    )

    details = pd.DataFrame(all_results)

    details_path = (
        OUTPUT_DIR / "infiltration_feature_engineering_details.csv"
    )
    details.to_csv(details_path, index=False)

    metric_columns = [
        "accuracy", "f1", "precision", "recall",
        "fpr", "roc_auc", "pr_auc",
    ]

    summary = (
        details.groupby(
            ["scenario", "feature_set", "model"]
        )[metric_columns]
        .agg(["mean", "std"])
        .reset_index()
    )

    summary_path = (
        OUTPUT_DIR / "infiltration_feature_engineering_summary.csv"
    )
    summary.to_csv(summary_path, index=False)

    print("\n" + "=" * 75)
    print("FINAL FEATURE ENGINEERING COMPARISON")
    print("=" * 75)

    for scenario in FILES:
        print(f"\n{scenario}:")

        result = (
            details[details["scenario"] == scenario]
            .groupby(["feature_set", "model"])[metric_columns]
            .mean()
            .sort_values("roc_auc", ascending=False)
        )

        print(result.round(4).to_string())

    print("\nSaved:")
    print(details_path)
    print(summary_path)


if __name__ == "__main__":
    main()
