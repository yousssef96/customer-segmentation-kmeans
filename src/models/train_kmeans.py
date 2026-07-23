import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score
import mlflow
from src.features.preprocessing import get_duration_parser
from src.utils.logger import logger
from src.config import REGISTERED_MODEL_NAME


def evaluate_cluster(data_transformed, labels) -> dict:
    try:
        logger.info("Computing silhouette score.")
        return {"silhouette_score": silhouette_score(data_transformed, labels)}
    except Exception:
        logger.exception("Failed to compute silhouette score.")
        raise


def build_cluster_pipeline(num_clusters: int, num_cols: list[str]) -> Pipeline:
    """Builds the parse -> scale -> KMeans pipeline."""
    try:
        logger.info(f"Building cluster pipeline with k={num_clusters}, {len(num_cols)} features.")

        scale_pipeline = ColumnTransformer(transformers=[
            ("scale", StandardScaler(), num_cols)
        ])

        return Pipeline(steps=[
            ("parse_duration", get_duration_parser()),
            ("preprocessor", scale_pipeline),
            ("kmeans", KMeans(n_clusters=num_clusters, random_state=42)),
        ])
    except Exception:
        logger.exception("Failed to build cluster pipeline.")
        raise


def kmeans_fit_log(data: pd.DataFrame, num_clusters: int, num_cols: list[str]) -> tuple[Pipeline, pd.Series]:
    """
    Fits a KMeans clustering pipeline and logs params, metrics, and the model to MLflow.

    Args:
        data (pd.DataFrame): Input data.
        num_clusters (int): Number of clusters for KMeans.
        num_cols (list[str]): Numeric feature columns to scale/cluster on.

    Returns:
        tuple[Pipeline, pd.Series]: Fitted pipeline and predicted cluster labels.
    """
    logger.info(f"Starting MLflow run: kmeans_k{num_clusters}")

    try:
        with mlflow.start_run(run_name=f"kmeans_k{num_clusters}"):
            mlflow.log_params({
                "n_clusters": num_clusters,
                "random_state": 42,
                "num_features": len(num_cols),
                "num_samples": len(data),
            })
            logger.info(f"Logged params: n_clusters={num_clusters}, num_features={len(num_cols)}, num_samples={len(data)}")

            cluster_pipeline = build_cluster_pipeline(num_clusters, num_cols)

            logger.info("Fitting cluster pipeline.")
            cluster_pipeline.fit(data)

            data_transformed = cluster_pipeline[:-1].transform(data)
            labels = cluster_pipeline.predict(data)
            logger.info("Pipeline fit complete. Labels predicted.")

            mlflow.log_metrics(evaluate_cluster(data_transformed, labels))

            inertia = cluster_pipeline.named_steps["kmeans"].inertia_
            mlflow.log_metric("inertia", inertia)
            logger.info(f"Logged inertia: {inertia:.4f}")

            cluster_counts = pd.Series(labels).value_counts().sort_index()
            cluster_counts.to_csv("cluster_sizes.csv")
            mlflow.log_artifact("cluster_sizes.csv")
            logger.info("Logged cluster_sizes.csv artifact.")

            mlflow.sklearn.log_model(
                cluster_pipeline,
                name="cluster_pipeline",
                registered_model_name=REGISTERED_MODEL_NAME,
                skops_trusted_types=["src.utils.utils.parse_session_duration"],
            )
            logger.info("Model logged to MLflow registry.")

            return cluster_pipeline, labels
    except Exception:
        logger.exception(f"Failed during kmeans_fit_log for k={num_clusters}.")
        raise