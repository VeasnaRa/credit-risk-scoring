"""Project configuration: paths, reproducibility constants, and dataset schema."""

from pathlib import Path

# Project directory paths
PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_PATH = PROJECT_ROOT / "data" / "hmeq.csv"
NOTEBOOKS_DIR = PROJECT_ROOT / "notebooks"
OUTPUTS_DIR = PROJECT_ROOT / "outputs"
FIGURES_DIR = OUTPUTS_DIR / "figures"
TABLES_DIR = OUTPUTS_DIR / "tables"

# Reproducibility, hold-out split, and cross-validation protocol
RANDOM_STATE = 42
TEST_SIZE = 0.30
N_CV_SPLITS = 5

# Plotting defaults for report-ready exports
FIGURE_DPI = 300

# Dataset schema
TARGET_COL = "BAD"

CATEGORICAL_COLS = [
    "REASON",
    "JOB",
]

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

# Semantic sub-groups within numerical predictors
CONTINUOUS_COLS = [
    "LOAN",
    "MORTDUE",
    "VALUE",
    "YOJ",
    "CLAGE",
    "DEBTINC",
]

COUNT_COLS = [
    "DEROG",
    "DELINQ",
    "NINQ",
    "CLNO",
]

FEATURE_COLS = NUMERICAL_COLS + CATEGORICAL_COLS
EXPECTED_COLS = [TARGET_COL] + FEATURE_COLS

# Human-readable labels for report tables and figures
VARIABLE_DESCRIPTIONS: dict[str, str] = {
    "BAD": "Loan default / serious delinquency indicator (1 = Bad, 0 = Paid)",
    "LOAN": "Requested home equity loan amount ($)",
    "MORTDUE": "Amount due on existing mortgage ($)",
    "VALUE": "Current market value of property ($)",
    "REASON": "Loan purpose (DebtCon = consolidation, HomeImp = improvement)",
    "JOB": "Applicant occupational category (6 classes)",
    "YOJ": "Years at present job",
    "DEROG": "Number of major derogatory credit reports",
    "DELINQ": "Number of delinquent credit lines",
    "CLAGE": "Age of oldest credit line (months)",
    "NINQ": "Number of recent credit inquiries",
    "CLNO": "Total number of credit lines",
    "DEBTINC": "Debt-to-income ratio (%)",
}
