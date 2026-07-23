import pandas as pd
from sklearn.preprocessing import FunctionTransformer
from src.utils.utils import parse_session_duration
from src.utils.logger import logger

def get_duration_parser() -> FunctionTransformer:
    """Returns a FunctionTransformer that parses session duration."""
    logger.info("Building session duration FunctionTransformer.")
    return FunctionTransformer(parse_session_duration)

def get_numeric_cols(df: pd.DataFrame, exclude: list[str]) -> list[str]:
    """
    Identifies numeric feature columns after parsing session duration.

    Args:
        df (pd.DataFrame): Raw input data.
        exclude (list[str]): Columns to exclude (e.g. ID columns).

    Returns:
        list[str]: Names of numeric columns to use as features.
    """
    try:
        logger.info(f"Identifying numeric columns, excluding: {exclude}")
        duration_parser = get_duration_parser()
        parsed = duration_parser.transform(df)
        num_cols = parsed.select_dtypes(include=[int, float]).drop(columns=exclude).columns.tolist()
        logger.info(f"Found {len(num_cols)} numeric columns: {num_cols}")
        return num_cols
    except Exception:
        logger.info("Failed to parse the DataFrame")
        raise



