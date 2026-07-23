import pandas as pd
from src.utils.logger import logger


def profile_clusters(df: pd.DataFrame, labels: pd.Series, num_cols: list[str]) -> pd.DataFrame:
    """
    Summarizes each cluster's feature distributions to support interpretation.

    Args:
        df (pd.DataFrame): Original (pre-scaling) feature data.
        labels (pd.Series): Cluster labels assigned by the fitted pipeline.
        num_cols (list[str]): Numeric feature columns to summarize.

    Returns:
        pd.DataFrame: Per-cluster mean, median, and count for each numeric feature.
    """
    try:
        logger.info(f"Profiling {len(set(labels))} clusters across {len(num_cols)} features.")

        profiled = df[num_cols].copy()
        profiled["cluster"] = labels

        summary = profiled.groupby("cluster").agg(["mean", "median", "count"])

        logger.info("Cluster profiling complete.")
        return summary
    except Exception:
        logger.exception("Failed to profile clusters.")
        raise


def cluster_sizes(labels: pd.Series) -> pd.Series:
    """
    Returns the number of records assigned to each cluster.

    Args:
        labels (pd.Series): Cluster labels assigned by the fitted pipeline.

    Returns:
        pd.Series: Count of records per cluster, indexed by cluster label.
    """
    try:
        logger.info("Computing cluster sizes.")
        sizes = pd.Series(labels).value_counts().sort_index()
        logger.info(f"Cluster sizes: {sizes.to_dict()}")
        return sizes
    except Exception:
        logger.exception("Failed to compute cluster sizes.")
        raise