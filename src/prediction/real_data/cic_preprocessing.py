from pathlib import Path

import numpy as np
import pandas as pd

from pandas.api.types import (
    is_bool_dtype,
    is_numeric_dtype,
    is_object_dtype,
    is_string_dtype,
)
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler


DATA_DIR = Path("/Users/emiliia/Desktop/CIC-IDS2017")

TARGET = "Label"

EXCLUDED_CLASSES = {
    "Infiltration",
    "Web Attack\u00A0 Sql Injection",
    "Heartbleed",
}


def _normalize_label(label: str) -> str:
    return " ".join(
        str(label)
        .replace("\u00A0", " ")
        .replace("\uFFFD", " ")
        .split()
    )


NON_NEGATIVE_FEATURES = [
    "Fwd Header Length",
    "Fwd Seg Size Min",
    "Bwd Header Length",
    "Flow Duration",
    "Flow Packets/s",
    "Flow Bytes/s",
    "Fwd IAT Min",
]


def _validate_dataframe(
    df: pd.DataFrame,
    name: str = "df",
    require_rows: bool = False,
) -> None:
    if not isinstance(df, pd.DataFrame):
        raise TypeError(
            f"{name} must be a pandas DataFrame; "
            f"got {type(df).__name__}."
        )

    if not df.columns.is_unique:
        raise ValueError(
            f"{name} contains duplicate column names."
        )

    if require_rows and df.empty:
        raise ValueError(
            f"{name} is empty."
        )


def load_cic_files(
    data_dir: str | Path = DATA_DIR,
) -> pd.DataFrame:
    data_dir = Path(data_dir)

    if not data_dir.exists():
        raise FileNotFoundError(
            f"CIC dataset directory does not exist: {data_dir}"
        )

    if not data_dir.is_dir():
        raise NotADirectoryError(
            f"CIC dataset path is not a directory: {data_dir}"
        )

    files = sorted(data_dir.glob("*.parquet"))

    if not files:
        raise FileNotFoundError(
            f"No Parquet files found in: {data_dir}"
        )

    frames = [
        pd.read_parquet(path)
        for path in files
    ]

    return pd.concat(
        frames,
        ignore_index=True,
    )


def prepare_multiclass_dataset(
    df: pd.DataFrame,
) -> pd.DataFrame:
    _validate_dataframe(df)

    if TARGET not in df.columns:
        raise KeyError(
            f"Required target column '{TARGET}' is missing."
        )

    excluded_normalized = {
        _normalize_label(label)
        for label in EXCLUDED_CLASSES
    }

    result = df.copy()
    result[TARGET] = result[TARGET].map(_normalize_label)

    result = result[
        ~result[TARGET].isin(excluded_normalized)
    ]

    return result.reset_index(drop=True)


def prepare_binary_dataset(
    df: pd.DataFrame,
) -> pd.DataFrame:
    _validate_dataframe(df)

    if TARGET not in df.columns:
        raise KeyError(
            f"Required target column '{TARGET}' is missing."
        )

    if df[TARGET].isna().any():
        raise ValueError(
            f"Target column '{TARGET}' contains missing labels."
        )

    result = df.copy()
    normalized_labels = result[TARGET].map(_normalize_label)

    result[TARGET] = (
        normalized_labels
        .ne("Benign")
        .astype("int8")
    )

    return result.reset_index(drop=True)


def clean_invalid_values(
    df: pd.DataFrame,
) -> pd.DataFrame:
    _validate_dataframe(df)

    result = df.copy()

    numeric_columns = result.select_dtypes(
        include=["number"]
    ).columns

    result[numeric_columns] = (
        result[numeric_columns].replace(
            [np.inf, -np.inf],
            np.nan,
        )
    )

    for feature in NON_NEGATIVE_FEATURES:
        if feature not in result.columns:
            continue

        if not is_numeric_dtype(result[feature].dtype):
            raise TypeError(
                f"Feature '{feature}' must have a numeric dtype; "
                f"got {result[feature].dtype}."
            )

        result.loc[
            result[feature] < 0,
            feature,
        ] = np.nan

    return result


def split_features_and_target(
    df: pd.DataFrame,
) -> tuple[pd.DataFrame, pd.Series]:
    _validate_dataframe(df)

    if TARGET not in df.columns:
        raise KeyError(
            f"Required target column '{TARGET}' is missing."
        )

    X = df.drop(columns=[TARGET])
    y = df[TARGET]

    if X.shape[1] == 0:
        raise ValueError(
            "No feature columns remain after removing the target."
        )

    return X, y


def build_preprocessor(
    X: pd.DataFrame,
    scale_numeric: bool = False,
) -> ColumnTransformer:
    _validate_dataframe(
        X,
        name="X",
        require_rows=True,
    )

    if X.shape[1] == 0:
        raise ValueError(
            "No feature columns were provided."
        )

    if not isinstance(scale_numeric, bool):
        raise TypeError(
            "scale_numeric must be a boolean."
        )

    numeric_features = []
    categorical_features = []
    unsupported_features = []

    for column in X.columns:
        dtype = X[column].dtype

        if is_bool_dtype(dtype):
            categorical_features.append(column)
        elif is_numeric_dtype(dtype):
            numeric_features.append(column)
        elif (
            is_object_dtype(dtype)
            or is_string_dtype(dtype)
            or isinstance(dtype, pd.CategoricalDtype)
        ):
            categorical_features.append(column)
        else:
            unsupported_features.append(
                f"{column} ({dtype})"
            )

    if unsupported_features:
        raise TypeError(
            "Unsupported feature dtypes: "
            + ", ".join(unsupported_features)
            + ". Convert these columns explicitly before preprocessing."
        )

    transformers = []

    if numeric_features:
        numeric_steps = [
            (
                "imputer",
                SimpleImputer(
                    strategy="median",
                    keep_empty_features=True,
                ),
            )
        ]

        if scale_numeric:
            numeric_steps.append(
                (
                    "scaler",
                    StandardScaler(),
                )
            )

        numeric_pipeline = Pipeline(
            steps=numeric_steps
        )

        transformers.append(
            (
                "numeric",
                numeric_pipeline,
                numeric_features,
            )
        )

    if categorical_features:
        categorical_pipeline = Pipeline(
            steps=[
                (
                    "imputer",
                    SimpleImputer(
                        strategy="most_frequent",
                        keep_empty_features=True,
                    ),
                ),
                (
                    "encoder",
                    OneHotEncoder(
                        handle_unknown="ignore",
                        sparse_output=True,
                    ),
                ),
            ]
        )

        transformers.append(
            (
                "categorical",
                categorical_pipeline,
                categorical_features,
            )
        )

    return ColumnTransformer(
        transformers=transformers
    )
