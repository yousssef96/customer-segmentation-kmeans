# Customer Segmentation with KMeans

Unsupervised customer segmentation on Google Analytics session data, built as a production-style ML pipeline with full MLflow experiment tracking and an interactive Streamlit app for exploring and predicting customer clusters.

## Overview

This project segments website visitors into behavioral clusters using KMeans clustering on session-level Google Analytics data (a 3-step engagement/conversion funnel). Visitors who did not convert (`Event 3 == 0`) are clustered into three interpretable business segments:

- **Non-Prospects** — low engagement, unlikely to convert
- **Prospects for Later Campaign** — moderate engagement, worth nurturing
- **Prospects for Re-Targeting** — high engagement, high-value retargeting candidates

The project follows a modular `src/` architecture with MLflow tracking, `skops` model serialization, and a Streamlit front end for interactive cluster exploration and live prediction.

## Features

- Modular, testable pipeline: data ingestion → feature preprocessing → model training → cluster profiling → serving
- Full MLflow experiment tracking (params, metrics, artifacts, model registry)
- Custom `sklearn` `FunctionTransformer` for parsing raw session duration strings into numeric features
- Safe model serialization via `skops` with explicit trusted-type declarations
- Per-cluster profiling (mean/median/count by feature) to support business interpretation of segments
- Interactive Streamlit app with cluster overview, feature profiling, and live prediction for new customers
- Unit tests for data loading and prediction logic (`pytest`)

## Tech Stack

- **Python** (managed with `uv`)
- **scikit-learn** — preprocessing pipeline, `KMeans`
- **MLflow** — experiment tracking, model registry
- **skops** — safe model serialization
- **Streamlit** — interactive front end
- **pandas** — data handling
- **pytest** — testing
- **loguru** — logging


## Setup

This project uses [`uv`](https://docs.astral.sh/uv/) for environment and dependency management.

```bash
# Clone the repo
git clone https://github.com/<your-username>/customer-segmentation-kmeans.git
cd customer-segmentation-kmeans

# Install dependencies
uv sync
```

## Usage

### 1. Train and log a model

Requires a local MLflow tracking server running at `http://127.0.0.1:5000` (or update `MLFLOW_TRACKING_URI` in `src/config.py`):

```bash
mlflow server --host 127.0.0.1 --port 5000
```

Then, in a separate terminal, run the training pipeline:

```bash
uv run python -m src.pipeline_run   # or your equivalent training/orchestration script
```

This loads the data, identifies numeric features, fits the KMeans pipeline, logs params/metrics/artifacts to MLflow, and registers the model.

### 2. Download the registered model for deployment

Since this app is designed to run without a live MLflow server (e.g. on Streamlit Community Cloud), the registered model artifact is downloaded once and committed to the repo:

```bash
uv run python download_model.py
```

This pulls the exact logged artifact for the chosen model version into `src/serving/model/`, which `predict.py` loads directly at runtime — no live MLflow connection required in production.

### 3. Run the Streamlit app

```bash
uv run streamlit run main.py
```

The app has three tabs:
- **Overview** — dataset snapshot and cluster size distribution
- **Cluster Profiles** — mean/median feature values per cluster, for business interpretation
- **Predict a New Customer** — enter session data to see which segment a new visitor falls into

### 4. Run tests

```bash
uv run pytest
```

## Modeling Notes

- Features are scaled with `StandardScaler` inside a `ColumnTransformer`, following a `parse → scale → cluster` pipeline structure.
- `k=3` was selected based on silhouette score and inertia across a range of cluster counts.
- The custom `parse_session_duration` function and any custom transformer classes are registered as `skops_trusted_types` when logging the model, since `skops` requires explicit trust declarations for non-default types.
- Model versions are tracked in the MLflow registry (`Best_customer_bucket_kmeans`); the deployed app loads a specific version's artifact directly rather than querying the registry live, to avoid a dependency on the training environment being online.

## Possible Extensions

- Add a model comparison step across a range of `k` values with automated selection
- Track cluster stability over time as new session data arrives
- Add SHAP-based feature attribution for cluster assignment explainability
- Extend the Streamlit app with a CSV upload option for batch cluster prediction

## License

This project is for portfolio and educational purposes.
