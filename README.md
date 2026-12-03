# Credit Scoring — HMEQ Project (M2 IMSD 2026–2027)

Credit risk modeling project for the **Master 2 IMSD Credit Scoring** course, predicting loan default (`BAD`) on the **HMEQ** dataset (`5,960` home equity loans) using interpretable statistical modeling and machine learning benchmarks.

---

## Project Summary & Deliverables

- **Source brief:** `Projet Scoring IMSD 2026 2027.pdf`
- **Objective:** Build a credit scoring model explaining **`BAD`** using the available predictors and relevant engineered features, backed by rigorous statistical analyses and business interpretation.
- **Deliverables:**
  1. **Report (`.doc`):** Maximum **25 pages** (excluding appendices). Writing quality (clarity, syntax, grammar, spelling) takes priority over length.
  2. **Commented source code:** Python implementation (clean, modular, reproducible).

---

## Dataset Overview (`hmeq.csv`)

- **Size:** 5,960 home equity loan applications, 13 columns (1 target + 12 predictors).
- **Target (`BAD`):**
  - `1` = Defaulted or seriously delinquent: **1,189** (19.95%)
  - `0` = Paid loan: **4,771** (80.05%)
- **Predictors:**
  - `LOAN` (amount requested) — 0 missing
  - `MORTDUE` (existing mortgage balance) — 518 missing
  - `VALUE` (current property value) — 112 missing
  - `REASON` (`DebtCon`: 3,928; `HomeImp`: 1,780) — 252 missing
  - `JOB` (`Other`: 2,388; `ProfExe`: 1,276; `Office`: 948; `Mgr`: 767; `Self`: 193; `Sales`: 109) — 279 missing
  - `YOJ` (years at present job) — 515 missing
  - `DEROG` (major derogatory reports) — 708 missing
  - `DELINQ` (delinquent credit lines) — 580 missing
  - `CLAGE` (age of oldest credit line in months) — 308 missing
  - `NINQ` (recent credit inquiries) — 510 missing
  - `CLNO` (number of credit lines) — 222 missing
  - `DEBTINC` (debt-to-income ratio) — **1,267** missing

## Repository Structure

```text
credit-scoring/
├── data/
│   └── hmeq.csv                        # Raw dataset (read-only)
├── src/
│   ├── __init__.py
│   ├── config.py                       # Paths, random seed, CV folds, dataset schema
│   ├── preprocessing.py                # Data loading, hygiene checks, stratified split & CV
│   └── stats_tests.py                  # Univariate, MNAR tests, Mann-Whitney, Chi2/V, VIF, DeLong
├── notebooks/
│   ├── 00_basic_eda.ipynb              # Step-by-step raw data preview, missingness & basic EDA
│   └── 01_eda_and_missingness.ipynb    # Formal train-only statistical audit, MNAR & VIF tests
├── outputs/
│   ├── figures/                        # 300-DPI report-ready PNG figures
│   └── tables/                         # Summary CSV tables for the .doc report
├── PROJECT.md                          # Phased roadmap, task checklist, and decision log
├── requirements.txt                    # Stage-by-stage Python dependencies
└── README.md
```

> Additional folders (`notebooks/`, `outputs/figures/`, `outputs/tables/`) and modules will be added progressively as we move through EDA, feature engineering, WoE scorecard modeling, and validation.

---

## Quick Start

1. **Clone the repository**
   ```bash
   git clone <repo-url>
   cd credit-scoring
   ```

2. **Create and activate a virtual environment** (Windows PowerShell)
   ```powershell
   python -m venv .venv
   .\.venv\Scripts\Activate.ps1
   ```
   *(macOS/Linux: `python3 -m venv .venv && source .venv/bin/activate`)*

3. **Install dependencies**
   ```bash
   pip install -r requirements.txt
   ```

4. **Verify Stage 1 setup**
   ```bash
   python -c "from src.preprocessing import load_raw_data, split_train_test; df = load_raw_data(); tr, te = split_train_test(df); print(df.shape, tr.shape, te.shape)"
   ```

---

## Collaboration Guidelines

- **Protect raw data:** Never modify `data/hmeq.csv` directly.
- **Prevent data leakage:** Always perform the stratified train/test split (`RANDOM_STATE = 42`) before computing imputations, outlier bounds, or WoE bins.
- **Keep code modular & commented:** Put reusable functions in `src/` with clear docstrings; keep exploration and visual outputs in notebooks.
---


