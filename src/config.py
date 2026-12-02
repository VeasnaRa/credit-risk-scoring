"""Project Configuration"""

from pathlib import Path

# Project directories Path
PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_PATH = PROJECT_ROOT / "data" / "hmeq.csv"
OUTPUTS_DIR = PROJECT_ROOT / "outputs"
FIGURES_DIR = OUTPUTS_DIR / "figures"
TABLES_DIR = OUTPUTS_DIR / "tables"

# Reproducibility and train/test split settings
RANDOM_STATE = 42
TEST_SIZE = 0.30

# Dataset schema
TARGET_COL = "BAD"

CATEGORICAL_COLS = ["REASON", "JOB",]

NUMERICAL_COLS = [
    "LOAN",
    "MORTDUE",
    "VALUE",
    "YOJ",
    "DEROG",
    "DELINQ",
    "CLAGE",
    "NINQ",
    "CLNO",
    "DEBTINC",
]

FEATURE_COLS = NUMERICAL_COLS + CATEGORICAL_COLS
EXPECTED_COLS = [TARGET_COL] + FEATURE_COLS
