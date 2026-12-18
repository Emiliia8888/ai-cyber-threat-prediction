from pathlib import Path
import sys
import time

import numpy as np
import pandas as pd
from xgboost import XGBClassifier
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
    average_precision_score,
)

# Allow imports from the project root and this script's directory.
PROJECT_ROOT = Path(__file__).resolve().parents[3]
SCRIPT_DIR = Path(__file__).resolve().parent

sys.path.insert(0, str(PROJECT_ROOT))
sys.path.insert(0, str(SCRIPT_DIR))

from cic_clean_scenario_split import (
    TRAIN_FILES,
    load_files,
    remove_train_overlap,
    convert_to_binary,
)

from cic_preprocessing import (
    clean_invalid_values,
    split_features_and_target,
)


BOTNET_FILE = "Botnet-Friday-no-metadata.parquet"
THRESHOLD = 0.02
RANDOM_STATE = 42


def prepare_dataset(df):
    """Clean a CIC dataset and keep numeric model features."""
    df = clean_invalid_values(df.copy())
    df = convert_to_binary(df)

    X, y = split_features_and_target(df)

    # This experiment uses numeric features only.
    X = X.select_dtypes(include=[np.number]).copy()
    X = X.replace([np.inf, -np.inf], np.nan)

    # Preserve a consistent numeric representation.
    X = X.astype(float)

    # XGBoost can handle missing numeric values.
    y = pd.Series(y, index=X.index).astype(int)

    return X, y


def print_metrics(y_true, probabilities, threshold):
    """Print binary classification metrics at a fixed threshold."""
    predictions = (probabilities >= threshold).astype(int)

    print(f"\nThreshold: {threshold:.4f}")
    print(f"Accuracy:  {accuracy_score(y_true, predictions):.4f}")
    print(
        "Macro F1:  "
        f"{f1_score(y_true, predictions, average='macro', zero_division=0):.4f}"
    )
    print(
        "Attack precision: "
        f"{precision_score(y_true, predictions, zero_division=0):.4f}"
    )
    print(
        "Attack recall:    "
        f"{recall_score(y_true, predictions, zero_division=0):.4f}"
    )

    print("\nConfusion matrix [[TN, FP], [FN, TP]]:")
    print(confusion_matrix(y_true, predictions, labels=[0, 1]))

    print("\nClassification report:")
    print(
        classification_report(
            y_true,
            predictions,
            labels=[0, 1],
            target_names=["Normal", "Attack"],
            zero_division=0,
        )
    )

    if len(np.unique(y_true)) == 2:
        print(f"ROC-AUC:             {roc_auc_score(y_true, probabilities):.4f}")
        print(
            "Average precision:   "
            f"{average_precision_score(y_true, probabilities):.4f}"
        )


def print_probability_distribution(y_true, probabilities):
    """Compare model scores for normal traffic and attacks."""
    print("\n" + "=" * 75)
    print("PROBABILITY DISTRIBUTION")
    print("=" * 75)

    for label, name in [(0, "Normal traffic"), (1, "Attack traffic")]:
        scores = probabilities[np.asarray(y_true) == label]

        if len(scores) == 0:
            print(f"\n{name}: no records")
            continue

        print(f"\n{name}: {len(scores):,} records")
        print(f"  Mean:   {np.mean(scores):.6f}")
        print(f"  Median: {np.median(scores):.6f}")

        for percentile in [10, 25, 50, 75, 90, 95, 99]:
            value = np.percentile(scores, percentile)
            print(f"  P{percentile:<2}:    {value:.6f}")

        below = int(np.sum(scores < THRESHOLD))
        print(
            f"  Below threshold {THRESHOLD:.4f}: "
            f"{below:,} ({below / len(scores):.2%})"
        )


def print_feature_importance(model, feature_names, top_n=30):
    """Show the features with the highest XGBoost importance."""
    print("\n" + "=" * 75)
    print(f"TOP {top_n} XGBOOST FEATURES")
    print("=" * 75)

    importance = pd.DataFrame(
        {
            "feature": feature_names,
            "importance": model.feature_importances_,
        }
    )

    importance = importance.sort_values(
        "importance", ascending=False
    ).reset_index(drop=True)

    print(importance.head(top_n).to_string(index=False))

    output_path = (
        PROJECT_ROOT
        / "data"
        / "cic_botnet_feature_importance.csv"
    )
    output_path.parent.mkdir(parents=True, exist_ok=True)
    importance.to_csv(output_path, index=False)

    print(f"\nFull feature importance saved to: {output_path}")

    return importance


def print_attack_feature_comparison(
    X_train,
    y_train,
    X_botnet,
    y_botnet,
    importance,
    top_n=15,
):
    """Compare important features across training and Botnet traffic."""
    print("\n" + "=" * 75)
    print("IMPORTANT FEATURES: TRAINING ATTACKS VS FRIDAY BOTNET")
    print("=" * 75)

    train_attack_mask = np.asarray(y_train) == 1
    train_normal_mask = np.asarray(y_train) == 0
    botnet_attack_mask = np.asarray(y_botnet) == 1
    botnet_normal_mask = np.asarray(y_botnet) == 0

    rows = []

    for feature in importance["feature"].head(top_n):
        if feature not in X_train.columns or feature not in X_botnet.columns:
            continue

        train_attack = X_train.loc[train_attack_mask, feature].median()
        train_normal = X_train.loc[train_normal_mask, feature].median()
        botnet_attack = X_botnet.loc[botnet_attack_mask, feature].median()
        botnet_normal = X_botnet.loc[botnet_normal_mask, feature].median()

        rows.append(
            {
                "feature": feature,
                "train_normal_median": train_normal,
                "train_attack_median": train_attack,
                "botnet_normal_median": botnet_normal,
                "botnet_attack_median": botnet_attack,
            }
        )

    if not rows:
        print("No matching raw feature names were available for comparison.")
        return

    comparison = pd.DataFrame(rows)

    with pd.option_context(
        "display.max_columns", None,
        "display.width", 220,
        "display.max_colwidth", 35,
    ):
        print(comparison.to_string(index=False))

    output_path = (
        PROJECT_ROOT
        / "data"
        / "cic_botnet_top_feature_comparison.csv"
    )
    comparison.to_csv(output_path, index=False)
    print(f"\nFeature comparison saved to: {output_path}")


def main():
    start_time = time.time()

    print("=" * 75)
    print("CIC-IDS2017: BOTNET MODEL DIAGNOSTICS")
    print("=" * 75)
    print(f"Project root: {PROJECT_ROOT}")
    print(f"Botnet file:  {BOTNET_FILE}")
    print(f"Threshold:    {THRESHOLD}")

    # ---------------------------------------------------------
    # 1. Load training data: Monday through Thursday.
    # ---------------------------------------------------------
    print("\n[1/6] Loading Monday-Thursday training data...")

    train_raw = load_files(TRAIN_FILES).drop_duplicates()
    print(f"Training rows after deduplication: {len(train_raw):,}")

    # ---------------------------------------------------------
    # 2. Load Friday Botnet data and remove exact overlap.
    # ---------------------------------------------------------
    print("\n[2/6] Loading Friday Botnet data...")

    botnet_raw = load_files([BOTNET_FILE])

    print(f"Botnet rows before overlap removal: {len(botnet_raw):,}")

    botnet_raw = remove_train_overlap(
        train_raw,
        botnet_raw,
    )

    print(f"Training rows after overlap removal: {len(train_raw):,}")
    print(f"Botnet rows after overlap removal:   {len(botnet_raw):,}")

    # ---------------------------------------------------------
    # 3. Clean and prepare features.
    # ---------------------------------------------------------
    print("\n[3/6] Preparing numeric features...")

    X_train, y_train = prepare_dataset(train_raw)
    X_botnet, y_botnet = prepare_dataset(botnet_raw)

    # Match the feature columns and order to the training data.
    X_botnet = X_botnet.reindex(columns=X_train.columns)

    print(f"Numeric features: {X_train.shape[1]}")
    print(f"Training rows:    {len(X_train):,}")
    print(f"Training normal:  {int((y_train == 0).sum()):,}")
    print(f"Training attacks: {int((y_train == 1).sum()):,}")
    print(f"Botnet rows:      {len(X_botnet):,}")
    print(f"Botnet normal:    {int((y_botnet == 0).sum()):,}")
    print(f"Botnet attacks:   {int((y_botnet == 1).sum()):,}")

    # ---------------------------------------------------------
    # 4. Train the same binary XGBoost configuration.
    # ---------------------------------------------------------
    print("\n[4/6] Training XGBoost...")
    print("This may take several seconds.")

    positives = int((y_train == 1).sum())
    negatives = int((y_train == 0).sum())

    if positives == 0 or negatives == 0:
        raise ValueError("Training data must contain both classes.")

    model = XGBClassifier(
        n_estimators=200,
        learning_rate=0.05,
        subsample=0.8,
        colsample_bytree=0.8,
        objective="binary:logistic",
        eval_metric="logloss",
        scale_pos_weight=negatives / positives,
        random_state=RANDOM_STATE,
        n_jobs=-1,
        tree_method="hist",
        max_depth=4,
        min_child_weight=10,
        reg_lambda=10.0,
        reg_alpha=0.1,
        gamma=0.1,
    )

    model.fit(X_train, y_train)

    print("Training completed.")
    print(f"Elapsed time: {time.time() - start_time:.1f} seconds")

    # ---------------------------------------------------------
    # 5. Evaluate on Friday Botnet.
    # ---------------------------------------------------------
    print("\n[5/6] Evaluating on Friday Botnet...")

    probabilities = model.predict_proba(X_botnet)[:, 1]

    print_metrics(y_botnet, probabilities, THRESHOLD)
    print_probability_distribution(y_botnet, probabilities)

    # ---------------------------------------------------------
    # 6. Inspect feature importance and feature distributions.
    # ---------------------------------------------------------
    print("\n[6/6] Analysing model features...")

    importance = print_feature_importance(
        model,
        list(X_train.columns),
        top_n=30,
    )

    print_attack_feature_comparison(
        X_train,
        y_train,
        X_botnet,
        y_botnet,
        importance,
        top_n=15,
    )

    print("\n" + "=" * 75)
    print("DIAGNOSTICS COMPLETE")
    print("=" * 75)
    print(
        "This script does not modify or overwrite your saved model."
    )
    print(
        "Friday Botnet results are diagnostic only; "
        "do not use them to tune the model threshold."
    )


if __name__ == "__main__":
    main()
