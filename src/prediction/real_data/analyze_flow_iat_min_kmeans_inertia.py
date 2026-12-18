from __future__ import annotations

import numpy as np
import pandas as pd

from evaluate_tcp_sampling_stability import SAMPLE_SEEDS

from analyze_infiltration_fp_clusters import (
    CLUSTER_CANDIDATES,
    CLUSTER_SCALE_CLIP,
    RANDOM_STATE,
)

from analyze_infiltration_fp_common_rows import (
    OUTPUT_DIR,
    ASSIGNMENTS_FILE,
    PROFILES_FILE,
    BASELINE,
    ABLATION,
    REMOVED_FEATURE,
    OVERLAP_POLICIES,
    get_variant_rows,
    get_usable_features,
    load_source_scaler,
)


OUTPUT_FILE = OUTPUT_DIR / "flow_iat_min_kmeans_inertia.csv"
SUMMARY_FILE = OUTPUT_DIR / "flow_iat_min_kmeans_inertia_summary.csv"


def run():
    output_files = (OUTPUT_FILE, SUMMARY_FILE)
    existing_outputs = [path for path in output_files if path.exists()]
    if existing_outputs:
        raise FileExistsError(
            "Refusing to overwrite existing outputs: "
            + ", ".join(str(path) for path in existing_outputs)
        )
    missing_inputs = [
        path for path in (ASSIGNMENTS_FILE, PROFILES_FILE)
        if not path.is_file()
    ]
    if missing_inputs:
        raise FileNotFoundError(
            "Required input files not found: "
            + ", ".join(str(path) for path in missing_inputs)
        )
    assignments = pd.read_csv(ASSIGNMENTS_FILE)
    profiles = pd.read_csv(PROFILES_FILE)

    results = []

    for seed in SAMPLE_SEEDS:
        print(f"\n{'=' * 70}\nSEED {seed}\n{'=' * 70}")

        source_features, _, scaler = load_source_scaler(seed)

        feature_positions = {
            name: i for i, name in enumerate(source_features)
        }

        for policy in OVERLAP_POLICIES:
            baseline = get_variant_rows(
                assignments, seed, BASELINE, policy
            )

            ablation = get_variant_rows(
                assignments, seed, ABLATION, policy
            )

            ablation_ids = set(ablation["target_row_id"])

            common_ids = baseline.loc[
                baseline["target_row_id"].isin(ablation_ids),
                "target_row_id",
            ].tolist()
            if not common_ids:
                raise ValueError(
                    f"No common FP rows for seed={seed}, policy={policy}"
                )

            baseline_features = get_usable_features(
                profiles, seed, BASELINE, policy
            )

            ablation_features = get_usable_features(
                profiles, seed, ABLATION, policy
            )

            common_features = [
                feature
                for feature in baseline_features
                if feature in set(ablation_features)
                and feature != REMOVED_FEATURE
            ]

            rows = baseline.set_index("target_row_id").loc[common_ids]

            X_raw = rows[source_features].to_numpy(dtype=float)
            if not np.isfinite(X_raw).all():
                raise ValueError(
                    f"Non-finite source features for seed={seed}, policy={policy}"
                )
            X_scaled = scaler.transform(X_raw)

            feature_names = common_features + [REMOVED_FEATURE]

            missing_features = [
                feature for feature in feature_names
                if feature not in feature_positions
            ]
            if missing_features:
                raise ValueError(
                    f"Features missing from source scaler for seed={seed}: "
                    + ", ".join(missing_features)
                )
            indices = [
                feature_positions[feature]
                for feature in feature_names
            ]

            X = np.clip(
                X_scaled[:, indices],
                -CLUSTER_SCALE_CLIP,
                CLUSTER_SCALE_CLIP,
            )

            print(
                f"\nPolicy: {policy}, "
                f"common FP rows: {len(X)}, "
                f"features: {X.shape[1]}"
            )

            for k in CLUSTER_CANDIDATES:
                from sklearn.cluster import KMeans

                model = KMeans(
                    n_clusters=k,
                    random_state=RANDOM_STATE,
                    n_init=20,
                )

                labels = model.fit_predict(X)

                # Residuals from the assigned cluster centroids.
                residuals = X - model.cluster_centers_[labels]

                # Sum of squared residuals for each feature.
                feature_ss = np.sum(residuals ** 2, axis=0)

                total_ss = float(feature_ss.sum())
                removed_ss = float(feature_ss[-1])
                common_ss = float(feature_ss[:-1].sum())

                # Verify that the feature-wise sum matches KMeans inertia.
                if not np.isclose(
                    total_ss,
                    model.inertia_,
                    rtol=1e-7,
                    atol=1e-7,
                ):
                    raise RuntimeError(
                        f"Inertia mismatch: calculated={total_ss}, "
                        f"KMeans={model.inertia_}"
                    )

                removed_share = (
                    removed_ss / total_ss if total_ss > 0 else np.nan
                )

                common_share = (
                    common_ss / total_ss if total_ss > 0 else np.nan
                )

                result = {
                    "sample_seed": seed,
                    "overlap_policy": policy,
                    "k": k,
                    "n_common_fp": len(X),
                    "n_features": X.shape[1],
                    "n_common_features": len(common_features),
                    "kmeans_inertia": float(model.inertia_),
                    "total_ss": total_ss,
                    "common_features_ss": common_ss,
                    "flow_iat_min_ss": removed_ss,
                    "common_features_share": common_share,
                    "flow_iat_min_share": removed_share,
                    "flow_iat_min_share_pct": removed_share * 100,
                }

                results.append(result)

                print(
                    f"k={k}: "
                    f"inertia={model.inertia_:.4f}, "
                    f"Flow IAT Min SS={removed_ss:.4f}, "
                    f"share={removed_share:.4%}"
                )

    if not results:
        raise ValueError("No KMeans inertia results were generated")
    result_df = pd.DataFrame(results)
    result_df.to_csv(OUTPUT_FILE, index=False, mode="x")

    summary = (
        result_df.groupby("k")
        .agg(
            n_runs=("flow_iat_min_share", "count"),
            share_mean=("flow_iat_min_share", "mean"),
            share_std=("flow_iat_min_share", "std"),
            share_min=("flow_iat_min_share", "min"),
            share_max=("flow_iat_min_share", "max"),
            mean_inertia=("kmeans_inertia", "mean"),
            mean_flow_iat_min_ss=("flow_iat_min_ss", "mean"),
        )
        .reset_index()
    )

    summary["share_mean_pct"] = summary["share_mean"] * 100
    summary["share_std_pct"] = summary["share_std"] * 100
    summary["share_min_pct"] = summary["share_min"] * 100
    summary["share_max_pct"] = summary["share_max"] * 100

    summary.to_csv(SUMMARY_FILE, index=False, mode="x")

    print("\nSUMMARY")
    print(
        summary[
            [
                "k",
                "n_runs",
                "share_mean_pct",
                "share_std_pct",
                "share_min_pct",
                "share_max_pct",
            ]
        ].to_string(index=False)
    )

    print(f"\nDetailed results: {OUTPUT_FILE}")
    print(f"Summary: {SUMMARY_FILE}")


if __name__ == "__main__":
    run()
