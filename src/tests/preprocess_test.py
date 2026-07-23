from src.data_ingestion.load_data import load_data
from src.features.preprocessing import get_duration_parser, get_numeric_cols
from src.utils.utils import parse_session_duration
from pathlib import Path

exclude= ['Client ID']

file_path = Path("data/raw/Experian Step Up Google Analytics Data.xlsx")
df = load_data(file_path=file_path)
get_numeric_cols(df=df, exclude=exclude)
