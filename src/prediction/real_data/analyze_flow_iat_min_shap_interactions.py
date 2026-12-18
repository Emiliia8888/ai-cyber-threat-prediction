
import numpy as np
import pandas as pd
import shap

from sklearn.impute import SimpleImputer
from sklearn.model_selection import train_test_split

from compare_infiltration_feature_engineering import (
    FILES,
    OUTPUT_DIR,
    build_models,
)

from evaluate_tcp_sampling_stability import (
    load_tcp_sample,
)


FEATURE = "Flow IAT Min"
SAMPLE_SEED = 42
RANDOM_STATE = 42

# Кількість рядків кожного класу для SHAP.
SHAP_PER_CLASS = 150

DETAILS_FILE = OUTPUT_DIR / "flow_iat_min_shap_interactions_details.csv"
SUMMARY_FILE = OUTPUT_DIR / "flow_iat_min_shap_interactions_summary.csv"


def prepare_data(X):
    X = X.copy()
    X = X.replace([np.inf, -np.inf], np.nan)
    return X


def get_shap_interactions(model, X):
    explainer = shap.TreeExplainer(model)

    values = explainer.shap_interaction_values(X)

    # Сумісність із різними форматами виходу SHAP.
    if isinstance(values, list):
        values = values[1]

    values = np.asarray(values)

    if values.ndim == 4:
        # Для моделей із додатковою віссю класів.
        values = values[:, :, :, -1]

    if values.ndim != 3:
        raise ValueError(
            f"Unexpected SHAP interaction shape: {values.shape}"
        )

    expected_shape = (len(X), X.shape[1], X.shape[1])
    if values.shape != expected_shape:
        raise ValueError(
            f"SHAP interaction shape mismatch: expected "
            f"{expected_shape}, got {values.shape}"
        )

    return values


def calculate_interactions(
    model,
    X,
    y,
    scenario,
    direction,
    feature_names,
):
    rows = []
    y = np.asarray(y)
    if len(X) == 0 or len(y) == 0:
        raise ValueError(f"Empty data for {scenario} in {direction}.")
    if len(X) != len(y):
        raise ValueError(
            f"X/y length mismatch for {scenario} in {direction}: "
            f"{len(X)} rows vs {len(y)} labels."
        )
    if FEATURE not in feature_names:
        raise ValueError(f"{FEATURE} is missing from feature_names.")
    present_classes = set(np.unique(y).tolist())
    if not {0, 1}.issubset(present_classes):
        raise ValueError(
            f"Both classes (0 and 1) are required for {scenario} "
            f"in {direction}; found {sorted(present_classes)}."
        )
    feature_index = feature_names.index(FEATURE)
    for class_id, class_name in [(0, "Benign"), (1, "Infiltration")]:
        class_positions = np.flatnonzero(y == class_id)
        rng = np.random.default_rng(
            RANDOM_STATE + class_id
        )

        selected = rng.choice(
            class_positions,
            size=min(SHAP_PER_CLASS, len(class_positions)),
            replace=False,
        )

        X_class = X.iloc[selected]

        print(
            f"  {scenario}, {class_name}: "
            f"calculating SHAP for {len(selected)} rows"
        )

        interaction_values = get_shap_interactions(
            model,
            X_class,
        )

        # Взаємодії Flow IAT Min з усіма іншими ознаками.
        for j, other_feature in enumerate(feature_names):
            if j == feature_index:
                continue

            pair_values = interaction_values[
                :, feature_index, j
            ]

            rows.append({
                "direction": direction,
                "scenario": scenario,
                "class": class_name,
                "feature": other_feature,
                "mean_abs_interaction": np.mean(
                    np.abs(pair_values)
                ),
                "mean_signed_interaction": np.mean(
                    pair_values
                ),
            })

        del interaction_values

    return rows


def main():
    output_files = (DETAILS_FILE, SUMMARY_FILE)
    existing_outputs = [path for path in output_files if path.exists()]
    if existing_outputs:
        raise FileExistsError(
            "Refusing to overwrite existing outputs: "
            + ", ".join(str(path) for path in existing_outputs)
        )
    input_files = tuple(FILES.values())
    missing_inputs = [path for path in input_files if not path.is_file()]
    if missing_inputs:
        raise FileNotFoundError(
            "Required input files not found: "
            + ", ".join(str(path) for path in missing_inputs)
        )
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    all_rows = []

    print("=" * 90)
    print("FLOW IAT MIN — SHAP INTERACTION ANALYSIS")
    print("=" * 90)

    for source_name, target_name in [
        ("Infil1", "Infil2"),
        ("Infil2", "Infil1"),
    ]:
        direction = f"{source_name}_to_{target_name}"

        print("\n" + "=" * 90)
        print(f"TRANSFER: {direction}")
        print("=" * 90)

        X_source, y_source = load_tcp_sample(
            FILES[source_name],
            SAMPLE_SEED,
        )

        X_target, y_target = load_tcp_sample(
            FILES[target_name],
            SAMPLE_SEED,
        )

        for scenario, X, y in (
            (source_name, X_source, y_source),
            (target_name, X_target, y_target),
        ):
            y_array = np.asarray(y)
            if len(X) == 0 or len(y_array) == 0:
                raise ValueError(f"Empty data for {scenario}.")
            if len(X) != len(y_array):
                raise ValueError(
                    f"X/y length mismatch for {scenario}: "
                    f"{len(X)} rows vs {len(y_array)} labels."
                )
            if not {0, 1}.issubset(set(np.unique(y_array).tolist())):
                raise ValueError(
                    f"Both classes (0 and 1) are required for {scenario}; "
                    f"found {sorted(np.unique(y_array).tolist())}."
                )
            if not X.columns.is_unique:
                raise ValueError(f"Duplicate feature names in {scenario}.")

        # Однаковий порядок ознак.
        feature_names = list(X_source.columns)
        missing_target_features = [
            name for name in feature_names if name not in X_target.columns
        ]
        if missing_target_features:
            raise ValueError(
                f"Target {target_name} is missing source features: "
                + ", ".join(missing_target_features)
            )

        X_target = X_target.reindex(
            columns=feature_names
        )

        if FEATURE not in feature_names:
            raise ValueError(
                f"{FEATURE} is missing from feature columns"
            )

        X_source = prepare_data(X_source)
        X_target = prepare_data(X_target)

        # Навчаємося лише на source.
        X_train, X_valid, y_train, y_valid = train_test_split(
            X_source,
            y_source,
            test_size=0.2,
            random_state=RANDOM_STATE,
            stratify=y_source,
        )

        empty_train_features = X_train.columns[
            X_train.isna().all()
        ].tolist()
        if empty_train_features:
            raise ValueError(
                "Features entirely missing in source training split: "
                + ", ".join(empty_train_features)
            )
        imputer = SimpleImputer(strategy="median")

        X_train_values = imputer.fit_transform(X_train)
        if X_train_values.shape[1] != len(feature_names):
            raise ValueError(
                "Imputed feature count mismatch: "
                f"expected {len(feature_names)}, got {X_train_values.shape[1]}."
            )
        X_train_imp = pd.DataFrame(
            X_train_values,
            columns=feature_names,
            index=X_train.index,
        )

        X_valid_imp = pd.DataFrame(
            imputer.transform(X_valid),
            columns=feature_names,
            index=X_valid.index,
        )

        X_target_imp = pd.DataFrame(
            imputer.transform(X_target),
            columns=feature_names,
            index=X_target.index,
        )

        model = build_models()["XGBoost"]

        model.fit(X_train_imp, y_train)

        print(
            f"\nModel trained on {source_name}: "
            f"{len(X_train_imp)} rows, "
            f"{len(feature_names)} features"
        )

        # Пояснюємо source validation та target data.
        all_rows.extend(
            calculate_interactions(
                model,
                X_valid_imp,
                np.asarray(y_valid),
                source_name,
                direction,
                feature_names,
            )
        )

        all_rows.extend(
            calculate_interactions(
                model,
                X_target_imp,
                np.asarray(y_target),
                target_name,
                direction,
                feature_names,
            )
        )

        print(f"\nCompleted: {direction}")

    if not all_rows:
        raise ValueError("No SHAP interaction results were produced.")

    details = pd.DataFrame(all_rows)
    details.to_csv(DETAILS_FILE, index=False, mode="x")

    # Порівнюємо середні взаємодії для кожного напрямку
    # перенесення та класу.
    summary = (
        details
        .groupby(
            ["direction", "scenario", "class", "feature"],
            as_index=False,
        )
        .agg(
            mean_abs_interaction=(
                "mean_abs_interaction", "mean"
            ),
            mean_signed_interaction=(
                "mean_signed_interaction", "mean"
            ),
        )
    )

    summary.to_csv(SUMMARY_FILE, index=False, mode="x")

    print("\n" + "=" * 110)
    print("TOP SHAP INTERACTIONS WITH FLOW IAT MIN")
    print("=" * 110)

    for direction in summary["direction"].unique():
        for scenario in [direction.split("_to_")[0],
                         direction.split("_to_")[1]]:

            for class_name in ["Benign", "Infiltration"]:
                subset = summary[
                    (summary["direction"] == direction)
                    & (summary["scenario"] == scenario)
                    & (summary["class"] == class_name)
                ].sort_values(
                    "mean_abs_interaction",
                    ascending=False,
                ).head(10)

                print(
                    f"\n{direction} | {scenario} | {class_name}"
                )

                print(
                    subset[
                        [
                            "feature",
                            "mean_abs_interaction",
                            "mean_signed_interaction",
                        ]
                    ].to_string(
                        index=False,
                        float_format=lambda x: f"{x:.6f}",
                    )
                )

    print("\nSaved:")
    print(DETAILS_FILE)
    print(SUMMARY_FILE)

    print("\nExperiment completed.")


if __name__ == "__main__":
    main()
