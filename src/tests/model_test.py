from src.data_ingestion.load_data import load_data
from src.features.preprocessing import get_duration_parser, get_numeric_cols
from src.models.train_kmeans import evaluate_cluster, build_cluster_pipeline, kmeans_fit_log
from src.utils.utils import parse_session_duration
from src.config import EXCLUDE_COLS, MLFLOW_TRACKING_URI, EXPERIMENT_NAME, RAW_DATA_PATH
from pathlib import Path
import mlflow

df = load_data(file_path=RAW_DATA_PATH)
num_cols = get_numeric_cols(df=df, exclude=EXCLUDE_COLS)

mlflow.set_tracking_uri(MLFLOW_TRACKING_URI)
mlflow.set_experiment(EXPERIMENT_NAME)

cluster_pipeline, labels = kmeans_fit_log(data=df, num_clusters=3, num_cols=num_cols)

print(cluster_pipeline)
print(labels[:10])