
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

from scipy.optimize import linear_sum_assignment
from sklearn.cluster import KMeans
from sklearn.impute import SimpleImputer
from sklearn.metrics import adjusted_rand_score
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import RobustScaler


# ---------------------------------------------------------
# 1. Project imports
# ---------------------------------------------------------

SCRIPT_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(SCRIPT_DIR))

from compare_infiltration_feature_engineering import (
    load_tcp_sample,
    FILES,
    SOURCE_NAME,
    RANDOM_STATE,
    CLUSTER_SCALE_CLIP,
)


# ---------------------------------------------------------
# 2. Configuration
# ---------------------------------------------------------

SEED = 99
POLICY = "overlap_kept"
K = 5
EXPECTED_ARI = 0.995279

BASE_DIR = Path("reports/behavior_relabeling_v2")

ASSIGNMENTS_FILE = (
    BASE_DIR
    / "fp_cluster_analysis_overlap_ablation"
    / "fp_cluster_assignments.csv"
)

OUTPUT_DIR = (
    BASE_DIR
    / "fp_cluster_feature_redundancy"
)

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


# ---------------------------------------------------------
# 3. Load saved assignments
# ---------------------------------------------------------

print("=== LOADING ASSIGNMENTS ===")

assignments = pd.read_csv(ASSIGNMENTS_FILE)

baseline = assignments[
    (assignments["sample_seed"] == SEED)
    & (assignments["feature_variant"] == "baseline_all_76")
    & (assignments["overlap_policy"] == POLICY)
].copy()

ablation = assignments[
    (assignments["sample_seed"] == SEED)
    & (assignments["feature_variant"] == "without_flow_iat_min")
    & (assignments["overlap_policy"] == POLICY)
].copy()

print("Seed:", SEED)
print("Policy:", POLICY)
print("Baseline rows:", len(baseline))
print("Flow IAT Min ablation rows:", len(ablation))

common_ids = sorted(
    set(baseline["target_row_id"])
    & set(ablation["target_row_id"])
)

baseline = (
    baseline.set_index("target_row_id")
    .loc[common_ids]
    .reset_index()
)

ablation = (
    ablation.set_index("target_row_id")
    .loc[common_ids]
    .reset_index()
)

print("Common rows:", len(common_ids))

if len(common_ids) == 0:
    raise ValueError("No common target rows found.")


# ---------------------------------------------------------
# 4. Load source data and reproduce preprocessing
# ---------------------------------------------------------

print("\n=== SOURCE PREPROCESSING ===")

source_df = load_tcp_sample(FILES[SOURCE_NAME], SEED)

feature_columns = [
    column
    for column in source_df.columns
    if column != "Label"
]

if len(feature_columns) != 76:
    raise ValueError(
        f"Expected 76 source features, found {len(feature_columns)}"
    )

X_source = source_df[feature_columns].copy()
y_source = source_df["Label"].copy()

X_train, _, y_train, _ = train_test_split(
    X_source,
    y_source,
    test_size=0.20,
    random_state=RANDOM_STATE,
    stratify=y_source,
)

imputer = SimpleImputer(strategy="median")
scaler = RobustScaler()

X_train_imputed = imputer.fit_transform(X_train)
scaler.fit(X_train_imputed)

print("Source features:", len(feature_columns))
print("Source training rows:", len(X_train))


# ---------------------------------------------------------
# 5. Prepare common target rows
# ---------------------------------------------------------

print("\n=== TARGET PREPARATION ===")

X_raw = baseline[feature_columns].copy()

X_imputed = imputer.transform(X_raw)
X_scaled = scaler.transform(X_imputed)

X_scaled = np.clip(
    X_scaled,
    -CLUSTER_SCALE_CLIP,
    CLUSTER_SCALE_CLIP,
)

X_full = X_scaled

dedup_features = [
    feature
    for feature in feature_columns
    if feature != "Flow IAT Min"
]

dedup_indices = [
    feature_columns.index(feature)
    for feature in dedup_features
]

X_dedup = X_scaled[:, dedup_indices]

print("Full feature count:", X_full.shape[1])
print("Ablation feature count:", X_dedup.shape[1])


# ---------------------------------------------------------
# 6. Refit KMeans
# ---------------------------------------------------------

print("\n=== KMEANS ===")

full_model = KMeans(
    n_clusters=K,
    random_state=RANDOM_STATE,
    n_init=20,
)

dedup_model = KMeans(
    n_clusters=K,
    random_state=RANDOM_STATE,
    n_init=20,
)

full_labels = full_model.fit_predict(X_full)
dedup_labels = dedup_model.fit_predict(X_dedup)

ari = adjusted_rand_score(full_labels, dedup_labels)


# ---------------------------------------------------------
# 7. Align cluster labels
# ---------------------------------------------------------

contingency = pd.crosstab(
    pd.Series(full_labels, name="full_76"),
    pd.Series(dedup_labels, name="without_flow_iat_min"),
).reindex(
    index=range(K),
    columns=range(K),
    fill_value=0,
)

row_ind, col_ind = linear_sum_assignment(
    -contingency.to_numpy()
)

mapping = {
    int(dedup_cluster): int(full_cluster)
    for full_cluster, dedup_cluster in zip(row_ind, col_ind)
}

aligned_dedup = np.array([
    mapping[label]
    for label in dedup_labels
])


# ---------------------------------------------------------
# 8. Compare row-level assignments
# ---------------------------------------------------------

details = pd.DataFrame({
    "target_row_id": common_ids,
    "full_76_cluster": full_labels,
    "deduplicated_cluster": dedup_labels,
    "deduplicated_aligned_cluster": aligned_dedup,
})

details["changed"] = (
    details["full_76_cluster"]
    != details["deduplicated_aligned_cluster"]
)

changed = details["changed"]
changed_rows = details.loc[changed].copy()

all_rows_file = (
    OUTPUT_DIR / "seed99_k5_duplicate_partition_all_rows.csv"
)

changed_rows_file = (
    OUTPUT_DIR / "seed99_k5_duplicate_partition_changes.csv"
)

details.to_csv(all_rows_file, index=False)
changed_rows.to_csv(changed_rows_file, index=False)


# ---------------------------------------------------------
# 9. Cluster sizes
# ---------------------------------------------------------

sizes = pd.DataFrame({
    "full_76": (
        pd.Series(full_labels)
        .value_counts()
        .reindex(range(K), fill_value=0)
    ),
    "deduplicated_aligned": (
        pd.Series(aligned_dedup)
        .value_counts()
        .reindex(range(K), fill_value=0)
    ),
})

sizes.index.name = "cluster"


# ---------------------------------------------------------
# 10. Results
# ---------------------------------------------------------

print("\n" + "=" * 65)
print("PARTITION COMPARISON: SEED 99, K=5")
print("=" * 65)

print(f"ARI: {ari:.6f}")
print("Rows compared:", len(details))
print("Changed assignments:", int(changed.sum()))
print("Unchanged assignments:", int((~changed).sum()))
print(f"Changed percentage: {changed.mean() * 100:.4f}%")

print("\n=== CLUSTER LABEL MAPPING ===")
print(mapping)

print("\n=== CONTINGENCY TABLE ===")
print(contingency.to_string())

print("\n=== CLUSTER SIZES ===")
print(sizes.to_string())

print("\n=== CHANGED ROWS ===")

if changed_rows.empty:
    print("No changed rows.")
else:
    print(changed_rows.to_string(index=False))

print("\n=== OUTPUT FILES ===")
print("All rows:", all_rows_file)
print("Changed rows:", changed_rows_file)

print("\n=== VALIDATION ===")
print(
    f"ARI matches expected {EXPECTED_ARI}:",
    bool(np.isclose(ari, EXPECTED_ARI, atol=0.000001)),
)

print("\nDiagnostic completed.")
