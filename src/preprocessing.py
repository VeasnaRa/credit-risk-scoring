"""Stage 1 data loading, hygiene auditing, stratified train/test split, and CV protocol."""

from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedKFold, train_test_split

from src.config import (
    CATEGORICAL_COLS,
    COUNT_COLS,
    DATA_PATH,
    EXPECTED_COLS,
    FEATURE_COLS,
    N_CV_SPLITS,
    NUMERICAL_COLS,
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
        # Treat blank strings (if any) as missing values
        df.loc[df[col] == "", col] = np.nan

    if df[TARGET_COL].isna().any():
        raise ValueError(f"Target column '{TARGET_COL}' contains missing values.")

    df[TARGET_COL] = df[TARGET_COL].astype(int)
    if not set(df[TARGET_COL].unique()).issubset({0, 1}):
        raise ValueError(f"Target column '{TARGET_COL}' must only contain 0 and 1.")

    return df[EXPECTED_COLS].copy()


def run_hygiene_checks(df: pd.DataFrame) -> pd.DataFrame:
    """Audit structural integrity, impossible records, and domain anomalies.

    We audit anomalies without dropping rows prior to splitting so that real-world
    credit distress or bureau anomalies (e.g., DEBTINC > 100% or corrupt CLAGE)
    are handled transparently via leak-free rules in Phase 3 rather than silent filtering.
    """
    n_total = len(df)

    # Masks for domain and structural checks
    exact_dup_mask = df.duplicated(keep=False)
    feature_dup_mask = df[FEATURE_COLS].duplicated(keep=False)
    neg_num_mask = (df[NUMERICAL_COLS] < 0).any(axis=1)

    non_int_count_mask = pd.Series(False, index=df.index)
    for col in COUNT_COLS:
        valid = df[col].notna()
        non_int_count_mask |= valid & ((df[col] % 1) != 0)

    # Bureau consistency anomalies
    clage_zero_clno_mask = (df["CLNO"] == 0) & (df["CLAGE"] > 0)
    clage_extreme_mask = df["CLAGE"] > 600  # > 50 years of credit history
    delinq_gt_clno_mask = df["DELINQ"] > df["CLNO"]

    # Collateral & leverage stress signals (not errors, but extreme domain regimes)
    underwater_mask = df["MORTDUE"] > df["VALUE"]
    combined_ltv_gt_1_mask = (df["MORTDUE"] + df["LOAN"]) > df["VALUE"]
    extreme_dti_mask = df["DEBTINC"] > 100

    checks = [
        (
            "Exact duplicate rows",
            "All 13 columns identical",
            exact_dup_mask,
            "None needed (0 duplicates)",
        ),
        (
            "Duplicate applicant profiles",
            "All 12 predictors identical",
            feature_dup_mask,
            "None needed (0 duplicates)",
        ),
        (
            "Negative numerical values",
            "Any numerical predictor < 0",
            neg_num_mask,
            "None needed (all values >= 0)",
        ),
        (
            "Non-integer count variables",
            "DEROG, DELINQ, NINQ, or CLNO fractional",
            non_int_count_mask,
            "None needed (all counts integer-valued)",
        ),
        (
            "Impossible CLAGE with zero credit lines",
            "CLNO == 0 and CLAGE > 0 (both > 1,150 mos)",
            clage_zero_clno_mask,
            "Cap/treat in Phase 3 (bureau sentinel code)",
        ),
        (
            "Extreme credit history length",
            "CLAGE > 600 months (> 50 years)",
            clage_extreme_mask,
            "Winsorize for linear models; bin via WoE",
        ),
        (
            "Delinquent lines exceed credit lines",
            "DELINQ > CLNO",
            delinq_gt_clno_mask,
            "Guard DELINQ / CLNO ratio in Phase 3",
        ),
        (
            "Pre-loan negative equity",
            "MORTDUE > VALUE",
            underwater_mask,
            "Retain; capture via LTV & EQUITY features",
        ),
        (
            "Combined LTV above 100%",
            "(MORTDUE + LOAN) > VALUE",
            combined_ltv_gt_1_mask,
            "Retain; strong collateral leverage signal",
        ),
        (
            "Extreme debt-to-income (> 100%)",
            "DEBTINC > 100",
            extreme_dti_mask,
            "Retain (100% default); cap for linear Logit, bin in WoE",
        ),
    ]

    rows = []
    for check_name, rule_desc, mask, action in checks:
        count = int(mask.sum())
        pct = 100.0 * count / n_total if n_total > 0 else 0.0
        bad_rate = float(df.loc[mask, TARGET_COL].mean() * 100.0) if count > 0 else np.nan
        rows.append(
            {
                "check": check_name,
                "rule": rule_desc,
                "flagged_n": count,
                "flagged_pct": round(pct, 2),
                "flagged_bad_rate_pct": round(bad_rate, 2) if not np.isnan(bad_rate) else np.nan,
                "handling_strategy": action,
            }
        )

    return pd.DataFrame(rows)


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


def get_cv_splitter(
    n_splits: int = N_CV_SPLITS,
    shuffle: bool = True,
    random_state: int = RANDOM_STATE,
) -> StratifiedKFold:
    """Return the canonical 5-fold stratified CV splitter for training evaluation.

    Sharing a single deterministic splitter guarantees identical fold assignments
    when comparing WoE Scorecard, continuous Logit, Random Forest, XGBoost, and LightGBM.
    """
    return StratifiedKFold(
        n_splits=n_splits,
        shuffle=shuffle,
        random_state=random_state,
    )


def summarize_split_protocol(
    full_df: pd.DataFrame,
    train_df: pd.DataFrame,
    test_df: pd.DataFrame,
    cv: StratifiedKFold | None = None,
) -> pd.DataFrame:
    """Summarize sample sizes, default rates, and DEBTINC missingness across splits and CV folds."""
    if cv is None:
        cv = get_cv_splitter()

    partitions: list[tuple[str, pd.DataFrame]] = [
        ("Full dataset", full_df),
        ("Train set (70%)", train_df),
        ("Test set (30% hold-out)", test_df),
    ]

    X_train, y_train = split_features_target(train_df)
    for fold_idx, (_, val_idx) in enumerate(cv.split(X_train, y_train), start=1):
        partitions.append((f"Train CV Fold {fold_idx} (val)", train_df.iloc[val_idx]))

    records = []
    for label, part_df in partitions:
        n_obs = len(part_df)
        n_bad = int(part_df[TARGET_COL].sum())
        bad_pct = 100.0 * n_bad / n_obs
        debtinc_miss_pct = 100.0 * part_df["DEBTINC"].isna().mean()
        complete_case_pct = 100.0 * part_df[FEATURE_COLS].notna().all(axis=1).mean()
        records.append(
            {
                "partition": label,
                "n_obs": n_obs,
                "n_bad": n_bad,
                "bad_rate_pct": round(bad_pct, 2),
                "debtinc_missing_pct": round(debtinc_miss_pct, 2),
                "complete_cases_pct": round(complete_case_pct, 2),
            }
        )

    return pd.DataFrame(records)
