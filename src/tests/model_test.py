from src.data_ingestion.load_data import load_data
from src.features.preprocessing import get_duration_parser, get_numeric_cols
from src.models.train_kmeans import evaluate_cluster, build_cluster_pipeline, kmeans_fit_log
from src.utils.utils import parse_session_duration
from pathlib import Path
import mlflow

exclude= ['Client ID']
mlflow.set_tracking_uri("http://127.0.0.1:5000")
mlflow.set_experiment(experiment_name="customer-bucket-kmeans")


file_path = Path("data/raw/Experian Step Up Google Analytics Data.xlsx")
df = load_data(file_path=file_path)

num_cols = get_numeric_cols(df=df, exclude=exclude)



kmeans_3, labels = kmeans_fit_log(data=df, num_clusters=3, num_cols=num_cols)

print(kmeans_3)
print(labels[:10])