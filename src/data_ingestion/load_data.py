import pandas as pd
from pathlib import Path
from src.utils.logger import logger

def load_data(file_path: str | Path) -> pd.DataFrame:
    """
    Loads Excel data into a pandas DataFrame.
    
    Args:
        file_path (str) : Path to Excel file
    
    Returns:
        pd.DataFrame: Loaded dataset.
    """
    try:
        logger.info(f'Attempting to load data from: {file_path}')
        df = pd.read_excel(file_path)
        logger.info(f"Successfully loaded {len(df)} rows.")
        return df
    except Exception:
        logger.exception("Failed to load CSV file")
        raise

