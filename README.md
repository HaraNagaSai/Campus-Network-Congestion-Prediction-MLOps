
# Campus Network Congestion Prediction - MLOps

## Project Overview

An end-to-end MLOps project that predicts campus network congestion using machine learning.

The system classifies network conditions into:

- Normal
- Congested

## Technology Stack

- Python 3.11
- Pandas and NumPy
- Scikit-learn
- Random Forest
- MLflow
- Prefect
- FastAPI
- SQLite
- Pytest
- GitHub Actions

## Project Architecture

Synthetic Dataset Generation
        |
        v
Data Preprocessing
        |
        v
Feature Engineering
        |
        v
Feature Store (SQLite)
        |
        v
Model Training (Random Forest)
        |
        v
MLflow Experiment Tracking
        |
        v
Model Evaluation
        |
        v
FastAPI Deployment
        |
        v
GitHub Actions CI

## Dataset Versions

- V1: 360 raw records
- V2: 510 raw records
- Common held-out dataset: 120 records

The model uses 15 engineered input features.

## Model Evaluation

| Metric | V1 | V2 |
|---|---:|---:|
| Accuracy | 81.67% | 95.00% |
| Precision | 74.07% | 92.31% |
| Recall | 98.36% | 98.36% |
| F1-score | 84.51% | 95.24% |

These metrics are based on synthetic held-out data, not real campus network measurements.

## Run the Project

### 1. Create virtual environment

```bash
python -m venv .venv
```

### 2. Activate environment (Windows)

```powershell
.venv\Scripts\Activate.ps1
```

### 3. Install dependencies

```bash
pip install -r requirements.txt
```

### 4. Run the Prefect pipeline

```bash
python workflows/mlops_pipeline.py
```

### 5. Run the API

```bash
uvicorn src.predict:app --host 127.0.0.1 --port 8000 --reload
```

API documentation:

http://127.0.0.1:8000/docs

### 6. Run tests

```bash
python -m pytest -v
```

## CI/CD

GitHub Actions automatically executes the pytest suite on pushes and pull requests targeting the main or master branch.

## Disclaimer

This project uses synthetic network traffic data for academic demonstration. Its evaluation metrics should not be interpreted as validated production performance.
