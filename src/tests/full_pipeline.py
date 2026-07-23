import mlflow

from src.config import (
    MLFLOW_TRACKING_URI,
    EXPERIMENT_NAME,
    RAW_DATA_PATH,
    EXCLUDE_COLS,
)
from src.data_ingestion.load_data import load_data
from src.features.preprocessing import get_numeric_cols
from src.models.train_kmeans import kmeans_fit_log
from src.models.profile_clusters import profile_clusters, cluster_sizes
from src.serving.predict import predict_clusters

df = load_data(file_path=RAW_DATA_PATH)
num_cols = get_numeric_cols(df=df, exclude=EXCLUDE_COLS)

mlflow.set_tracking_uri(MLFLOW_TRACKING_URI)
mlflow.set_experiment(EXPERIMENT_NAME)

cluster_pipeline, labels = kmeans_fit_log(data=df, num_clusters=3, num_cols=num_cols)

sizes = cluster_sizes(labels)
print("Cluster sizes:\n", sizes)

profile = profile_clusters(df=df, labels=labels, num_cols=num_cols)
print("Cluster profile:\n", profile)

sample_predictions = cluster_pipeline.predict(df.head(5))
print("Sample predictions (in-memory pipeline):\n", sample_predictions)