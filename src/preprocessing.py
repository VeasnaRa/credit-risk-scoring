"""Stage 1 data loading, basic validation, and stratified train/test splitting."""

from pathlib import Path

import pandas as pd
from sklearn.model_selection import train_test_split

from src.config import (
    CATEGORICAL_COLS,
    DATA_PATH,
    EXPECTED_COLS,
    FEATURE_COLS,
    RANDOM_STATE,
    TARGET_COL,
    TEST_SIZE,
)


def load_raw_data(path: Path = DATA_PATH) -> pd.DataFrame:
    """Load the raw HMEQ dataset and validate its basic structure.

    - Checks that all expected columns are present.
    - Strips accidental whitespace from categorical string values while keeping NaNs.
    - Verifies that the target column contains only 0 and 1 with no missing values.
    """
    df = pd.read_csv(path)

    missing_cols = [col for col in EXPECTED_COLS if col not in df.columns]
    if missing_cols:
        raise ValueError(f"Missing expected columns in dataset: {missing_cols}")

    # Clean whitespace on string values without turning NaN into the string "nan"
    for col in CATEGORICAL_COLS:
        mask = df[col].notna()
        df.loc[mask, col] = df.loc[mask, col].astype(str).str.strip()

    if df[TARGET_COL].isna().any():
        raise ValueError(f"Target column '{TARGET_COL}' contains missing values.")

    df[TARGET_COL] = df[TARGET_COL].astype(int)
    if not set(df[TARGET_COL].unique()).issubset({0, 1}):
        raise ValueError(f"Target column '{TARGET_COL}' must only contain 0 and 1.")

    return df[EXPECTED_COLS].copy()


def split_train_test(
    df: pd.DataFrame,
    test_size: float = TEST_SIZE,
    random_state: int = RANDOM_STATE,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Split the dataset into stratified train and test DataFrames.

    Stratifying on BAD preserves the ~20% default rate in both splits.
    All EDA decisions, imputations, and binning rules must be learned on train only.
    """
    train_df, test_df = train_test_split(
        df,
        test_size=test_size,
        random_state=random_state,
        stratify=df[TARGET_COL],
    )
    return train_df.reset_index(drop=True), test_df.reset_index(drop=True)


def split_features_target(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.Series]:
    """Separate predictor columns (X) from the target column (y)."""
    X = df[FEATURE_COLS].copy()
    y = df[TARGET_COL].copy()
    return X, y
