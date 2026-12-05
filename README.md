# Customer Behavior Prediction Platform

A Python-based customer analytics platform designed to predict customer churn, customer lifetime value (CLV), next-purchase timing and product preferences using historical retail transactions.

## Current Status

Week 1 completed — Data Processing, Exploratory Data Analysis (EDA) and Feature Engineering. Machine learning models are not yet implemented.

## Completed Features

- Processing of 1,067,371 retail transaction records.
- Data cleaning, validation, duplicate removal and return handling.
- Exploratory data analysis and customer behavior analysis.
- Generation of 20 historical predictors for 5,224 customers.
- Churn, future CLV, next-purchase timing and category target generation.
- Temporal data leakage prevention and automated testing.

## Technology Stack

Python 3.10, Pandas, NumPy, OpenPyXL, Matplotlib, Seaborn, Plotly, Jupyter, PyYAML, Pytest and Ruff.

## Installation

Clone the repository and open its root directory. Replace `<repository-url>` with the actual Git repository URL.

```powershell
git clone <repository-url>
cd customer-behavior-prediction
python -m venv .demo
.\.demo\Scripts\Activate.ps1
python -m pip install -r requirements.txt
python -m pip check
```

Use Python 3.10 (tested with Python 3.10.11). On Linux/macOS, activate the environment with `source .demo/bin/activate` instead.

## Dataset Setup

Download the [Online Retail II dataset](https://archive.ics.uci.edu/dataset/502/online+retail+ii) from the UCI Machine Learning Repository.

Place the Excel workbook at:

```text
data/raw/online_retail_II.xlsx
```

The workbook must contain both `Year 2009-2010` and `Year 2010-2011` sheets. Raw and generated datasets are excluded from Git. Manual download is used because the automated UCI import was unavailable during development.

## Run the Project

Execute these commands from the repository root in order:

```powershell
python -m src.data.pipeline
python -m src.features.pipeline
```

The first command cleans and validates the dataset. The second generates historical features and future targets.

Expected processed outputs:

| File | Rows | Columns |
| --- | ---: | ---: |
| `data/processed/customer_features.csv` | 5,224 | 11 |
| `data/processed/advanced_customer_features.csv` | 5,224 | 22 |
| `data/processed/customer_targets.csv` | 5,224 | 6 |

These counts apply to the original dataset and committed configuration.

## Run Automated Tests

The current automated test suite uses test fixtures and can be run without downloading the full retail dataset.

```powershell
python -m pytest tests -q
python -m pytest tests --cov=src --cov-report=term-missing
python -m ruff check src tests
```

Verified Week 1 results:

- 189 tests passed, zero failures.
- 94% reported statement coverage across measured modules.
- Zero Ruff linting errors.
- One known non-blocking date parsing warning from an invalid-date test.

## Run the Notebooks

After generating the datasets, execute:

```powershell
python -m jupyter nbconvert --to notebook --execute --inplace --ExecutePreprocessor.timeout=600 notebooks/01_eda.ipynb
python -m jupyter nbconvert --to notebook --execute --inplace --ExecutePreprocessor.timeout=600 notebooks/02_feature_engineering.ipynb
```

Both notebooks were verified with all 26 code cells executed and zero errors.

## Project Structure

```text
customer-behavior-prediction/
├── config/                 # Project configuration
├── data/                   # Raw, interim and processed datasets
├── notebooks/              # EDA and feature engineering
├── src/
│   ├── data/               # Loading, cleaning and validation
│   ├── features/           # Historical features and targets
│   └── utils/              # Configuration and logging
├── tests/                  # Automated tests
├── requirements.txt        # Pinned dependencies
├── .gitignore
└── README.md
```

## Challenges and Limitations

- Missing values, duplicate transactions and returns required careful cleaning.
- Product category rules were refined to improve historical revenue classification coverage from 51.64% to 78.35%; classification accuracy has not been independently measured.
- Discount sensitivity is estimated from historical price variation, not confirmed promotional discounts.
- Historical features use a strict prediction cutoff to prevent future transaction leakage. Training-only preprocessing will be implemented in Week 2.

## Upcoming Work

Classical machine learning, customer segmentation, deep learning, explainability, REST API, dashboard and Docker deployment.

## Dataset Attribution

Chen, D. (2012). Online Retail II [Dataset]. UCI Machine Learning Repository. https://doi.org/10.24432/C5CG6D. Licensed under CC BY 4.0.
