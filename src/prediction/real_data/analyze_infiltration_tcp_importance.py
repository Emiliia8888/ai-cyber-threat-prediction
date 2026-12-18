
from pathlib import Path
import sys

import numpy as np
import pandas as pd

from sklearn.impute import SimpleImputer
from sklearn.inspection import permutation_importance

SCRIPT_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(SCRIPT_DIR))

from evaluate_infiltration_tcp_transfer import load_tcp_scenario, FILES
from compare_infiltration_feature_engineering import build_models, OUTPUT_DIR


def main():
    X_train, _, y_train = load_tcp_scenario(FILES["Infil1"])
    X_test, _, y_test = load_tcp_scenario(FILES["Infil2"])

    # Remove exact feature-row overlaps between scenarios.
    target_hashes = set(
        pd.util.hash_pandas_object(X_test, index=False).to_numpy()
    )
    source_hashes = pd.util.hash_pandas_object(
        X_train, index=False
    )
    keep = ~source_hashes.isin(target_hashes).to_numpy()

    X_train = X_train.iloc[keep].reset_index(drop=True)
    y_train = y_train[keep]

    imputer = SimpleImputer(
        strategy="median",
        keep_empty_features=True,
    )

    X_train_imp = imputer.fit_transform(X_train)
    X_test_imp = imputer.transform(X_test)

    model = build_models()["XGBoost"]

    print("Training XGBoost on Infil1 TCP...")
    model.fit(X_train_imp, y_train)

    print("Calculating permutation importance on Infil2 TCP...")

    result = permutation_importance(
        model,
        X_test_imp,
        y_test,
        scoring="roc_auc",
        n_repeats=5,
        random_state=42,
        n_jobs=4,
    )

    importance = pd.DataFrame({
        "feature": X_train.columns,
        "importance_mean": result.importances_mean,
        "importance_std": result.importances_std,
    }).sort_values(
        "importance_mean",
        ascending=False,
    )

    output_path = (
        OUTPUT_DIR / "infiltration_tcp_permutation_importance.csv"
    )

    importance.to_csv(output_path, index=False)

    print("\nTOP 20 TCP FEATURES")
    print(importance.head(20).round(6).to_string(index=False))

    print("\nSaved:", output_path)


if __name__ == "__main__":
    main()
