import mlflow
from src.config import MLFLOW_TRACKING_URI, REGISTERED_MODEL_NAME, MODEL_VERSION

mlflow.set_tracking_uri(MLFLOW_TRACKING_URI)

model_uri = f"models:/{REGISTERED_MODEL_NAME}/{MODEL_VERSION}"


mlflow.artifacts.download_artifacts(
    artifact_uri=model_uri,
    dst_path="src/serving/model"
)

print("Model downloaded to src/serving/model")