
import numpy as np
import pandas as pd

from sklearn.impute import SimpleImputer
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
    average_precision_score,
    confusion_matrix,
)
from xgboost import XGBClassifier

from compare_infiltration_feature_engineering import (
    FILES,
    OUTPUT_DIR,
    build_models,
)

from evaluate_tcp_sampling_stability import (
    SAMPLE_SEEDS,
    load_tcp_sample,
)


RANDOM_STATE = 42

DETAILS_FILE = (
    OUTPUT_DIR / "flow_iat_min_interaction_ablation_details.csv"
)
SUMMARY_FILE = (
    OUTPUT_DIR / "flow_iat_min_interaction_ablation_summary.csv"
)

VARIANTS = {
    "baseline_all_76": [],
    "without_flow_iat_min": [
        "Flow IAT Min",
    ],
    "without_flow_iat_min_and_fwd_iat_min": [
        "Flow IAT Min",
        "Fwd IAT Min",
    ],
    "without_flow_iat_min_and_init_fwd_win": [
        "Flow IAT Min",
        "Init Fwd Win Bytes",
    ],
}


def clean_data(X):
    return X.replace([np.inf, -np.inf], np.nan).copy()


def build_model():
    # Використовуємо ті самі XGBoost гіперпараметри,
    # що й у попередніх експериментах.
    return build_models()["XGBoost"]


def evaluate_variant(
    X_source,
    y_source,
    X_target,
    y_target,
    removed_features,
):
    feature_columns = [
        col for col in X_source.columns
        if col not in removed_features
    ]

    X_train = X_source[feature_columns]
    X_test = X_target[feature_columns]

    imputer = SimpleImputer(strategy="median")

    X_train_imp = imputer.fit_transform(X_train)
    X_test_imp = imputer.transform(X_test)

    model = build_model()
    model.fit(X_train_imp, y_source)

    probabilities = model.predict_proba(X_test_imp)[:, 1]
    predictions = (probabilities >= 0.5).astype(int)

    tn, fp, fn, tp = confusion_matrix(
        y_target,
        predictions,
        labels=[0, 1],
    ).ravel()

    return {
        "n_features": len(feature_columns),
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
        "fpr": fp / (fp + tn) if (fp + tn) else np.nan,
        "roc_auc": roc_auc_score(y_target, probabilities),
        "pr_auc": average_precision_score(
            y_target, probabilities
        ),
        "tn": tn,
        "fp": fp,
        "fn": fn,
        "tp": tp,
    }


def main():
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    rows = []

    print("=" * 100)
    print("FLOW IAT MIN INTERACTION ABLATION")
    print("=" * 100)

    for seed in SAMPLE_SEEDS:
        print(f"\nSampling seed: {seed}")

        for source_name, target_name in [
            ("Infil1", "Infil2"),
            ("Infil2", "Infil1"),
        ]:
            direction = f"{source_name}_to_{target_name}"

            print(f"\nTransfer: {direction}")

            X_source, y_source = load_tcp_sample(
                FILES[source_name], seed
            )
            X_target, y_target = load_tcp_sample(
                FILES[target_name], seed
            )

            X_source = clean_data(X_source)
            X_target = clean_data(X_target)

            # Однакові ознаки та порядок колонок.
            common_features = [
                col for col in X_source.columns
                if col in X_target.columns
            ]

            X_source = X_source[common_features]
            X_target = X_target[common_features]

            for variant, removed in VARIANTS.items():
                missing = [
                    feature for feature in removed
                    if feature not in common_features
                ]

                if missing:
                    raise ValueError(
                        f"Missing features in {variant}: {missing}"
                    )

                result = evaluate_variant(
                    X_source,
                    np.asarray(y_source),
                    X_target,
                    np.asarray(y_target),
                    removed,
                )

                row = {
                    "sampling_seed": seed,
                    "direction": direction,
                    "variant": variant,
                    "removed_features": ", ".join(removed),
                    **result,
                }

                rows.append(row)

                print(
                    f"  {variant}: "
                    f"AUC={result['roc_auc']:.4f}, "
                    f"PR-AUC={result['pr_auc']:.4f}, "
                    f"F1={result['f1']:.4f}, "
                    f"FPR={result['fpr']:.4f}"
                )

    details = pd.DataFrame(rows)
    details.to_csv(DETAILS_FILE, index=False)

    metric_columns = [
        "accuracy",
        "precision",
        "recall",
        "f1",
        "fpr",
        "roc_auc",
        "pr_auc",
    ]

    summary = (
        details
        .groupby(
            ["direction", "variant", "n_features"],
            as_index=False,
        )[metric_columns]
        .agg(["mean", "std"])
    )

    summary.columns = [
        "_".join(str(part) for part in col if part)
        if isinstance(col, tuple)
        else col
        for col in summary.columns
    ]

    summary.to_csv(SUMMARY_FILE, index=False)

    print("\n" + "=" * 110)
    print("FINAL SUMMARY")
    print("=" * 110)

    for direction in details["direction"].unique():
        print(f"\n{direction}")

        subset = summary[
            summary["direction"] == direction
        ]

        display_columns = [
            "variant",
            "n_features",
            "roc_auc_mean",
            "roc_auc_std",
            "pr_auc_mean",
            "pr_auc_std",
            "f1_mean",
            "fpr_mean",
        ]

        print(
            subset[display_columns].to_string(
                index=False,
                float_format=lambda x: f"{x:.4f}",
            )
        )

    print("\nSaved:")
    print(DETAILS_FILE)
    print(SUMMARY_FILE)


if __name__ == "__main__":
    main()
