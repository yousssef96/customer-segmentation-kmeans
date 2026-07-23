from src.data_ingestion.load_data import load_data
from pathlib import Path

file_path = Path("data/raw/Experian Step Up Google Analytics Data.xlsx")
df = load_data(file_path=file_path)
print(df.head())