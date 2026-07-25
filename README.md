# Customer Segmentation with KMeans — BMW EV Launch Campaign

Unsupervised customer segmentation on website session data, built to answer a real marketing challenge: **how do you make an Electric Vehicle release a success?**

## Business Context

BMW is launching a new luxury EV priced at £70,000 and wants to attract potential buyers to book a test drive. Acting as BMW's marketing agency, the brief was to recommend how BMW should focus its £100,000 marketing budget to attract as many test drivers as possible, given that prior experience suggests likely buyers:

- live in urban areas with driveway access
- already own a BMW, or a comparable brand (e.g. Audi, Mercedes-Benz)

The challenge had two parts:
1. Use survey/questionnaire data to profile the type of person most likely to want a test drive (the target audience)
2. Use Google Analytics data to segment website visitors into three actionable groups: **Non-Prospects**, **Prospects for Re-Targeting**, and **Prospects for a Later Campaign**

**Note on data:** The dataset provided by Experian (a global data and analytics company)

Try it Live:  
https://customer-segmentation-kmeans-s5maymrrq2xt8b7diabeq4.streamlit.app/

## Overview

Website visitors who did not convert through the test-drive funnel (`Event 3 == 0`) are clustered using KMeans on their session behavior (sessions, bounce rate, event completions, conversion rates, session duration) into three business-actionable segments that map directly to marketing spend decisions:

- **Non-Prospects** — low engagement, unlikely to convert; not worth spend
- **Prospects for Later Campaign** — moderate engagement; worth nurturing over time rather than immediate spend
- **Prospects for Re-Targeting** — high engagement, high intent; the strongest candidates for immediate retargeting budget

The project follows a modular `src/` architecture with MLflow tracking, `skops` model serialization, and a Streamlit front end that lets BMW's marketing team explore segment sizes, profiles, and classify new visitors interactively — rather than reading the result off a static notebook.

## Features

- Modular, testable pipeline: data ingestion → feature preprocessing → model training → cluster profiling → serving
- Full MLflow experiment tracking (params, metrics, artifacts, model registry)
- Custom `sklearn` `FunctionTransformer` for parsing raw session duration strings into numeric features
- Safe model serialization via `skops` with explicit trusted-type declarations
- Per-cluster profiling (mean/median/count by feature) to support business interpretation of segments
- Interactive Streamlit app with cluster overview, feature profiling, and live prediction for new customers

## Tech Stack

- **Python** (managed with `uv`)
- **scikit-learn** — preprocessing pipeline, `KMeans`
- **MLflow** — experiment tracking, model registry
- **skops** — safe model serialization
- **Streamlit** — interactive front end
- **pandas** — data handling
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
