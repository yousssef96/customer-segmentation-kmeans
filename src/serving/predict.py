import pandas as pd
import mlflow
from src.utils.logger import logger
from pathlib import Path

MODEL_PATH = Path(__file__).parent / "model"

_model = None  # loaded once, reused across requests


def load_model(model_uri: str | None = None):
    """
    Loads the sklearn cluster pipeline, using a local artifact if available
    and falling back to the MLflow registry otherwise. Caches the result
    in memory so repeated calls don't reload from disk/registry.

    Args:
        model_uri (str | None): MLflow registry URI to use as a fallback,
            e.g. "models:/Best_customer_bucket_kmeans/1". Ignored if the
            local MODEL_PATH artifact exists.

    Returns:
        The loaded sklearn pipeline.
    """
    global _model

    if _model is not None:
        logger.info("Using cached model.")
        return _model

    try:
        if MODEL_PATH.exists():
            logger.info(f"Loading model from local path: {MODEL_PATH}")
            _model = mlflow.sklearn.load_model(str(MODEL_PATH))
        elif model_uri:
            logger.info(f"Local model not found. Loading from registry: {model_uri}")
            _model = mlflow.sklearn.load_model(model_uri)
        else:
            raise FileNotFoundError(
                f"No local model at {MODEL_PATH} and no model_uri provided."
            )

        logger.info("Model loaded successfully.")
        return _model
    except Exception:
        logger.exception(f"Failed to load model (local: {MODEL_PATH}, uri: {model_uri})")
        raise


def predict_clusters(data: pd.DataFrame, model_uri: str | None = None) -> pd.Series:
    """
    Predicts cluster labels for new data using the cached (or freshly loaded) model.

    Args:
        data (pd.DataFrame): Raw input data (same schema as training data).
        model_uri (str | None): MLflow registry URI, used only if no local
            model artifact is found.

    Returns:
        pd.Series: Predicted cluster label for each row.
    """
    try:
        model = load_model(model_uri)
        logger.info(f"Predicting clusters for {len(data)} rows.")
        labels = model.predict(data)
        logger.info("Prediction complete.")
        return pd.Series(labels, index=data.index, name="cluster")
    except Exception:
        logger.exception("Failed to predict clusters.")
        raise