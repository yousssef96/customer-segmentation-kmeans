import pandas as pd


def parse_session_duration(df : pd.DataFrame) -> pd.DataFrame:
    df['session_duration'] = pd.to_timedelta(
        df['Average Session Duration'].astype(str)
    ).dt.total_seconds().astype(int)
    return df.drop(columns=['Average Session Duration'])