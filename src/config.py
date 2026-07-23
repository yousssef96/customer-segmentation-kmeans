from pathlib import Path


MLFLOW_TRACKING_URI = "http://127.0.0.1:5000"
EXPERIMENT_NAME = "customer-bucket-kmeans"
REGISTERED_MODEL_NAME = "Best_customer_bucket_kmeans"
MODEL_VERSION = 3


RAW_DATA_PATH = Path("data/raw/Experian Step Up Google Analytics Data.xlsx")
EXCLUDE_COLS = ["Client ID"]