import streamlit as st
import pandas as pd

from src.config import RAW_DATA_PATH, EXCLUDE_COLS, REGISTERED_MODEL_NAME, MODEL_VERSION
from src.data_ingestion.load_data import load_data
from src.features.preprocessing import get_numeric_cols
from src.models.profile_clusters import profile_clusters, cluster_sizes
from src.serving.predict import predict_clusters
from src.utils.logger import logger

st.set_page_config(page_title="Customer Bucket KMeans", layout="wide")
st.title("Customer Segmentation — KMeans Clustering")


@st.cache_data
def load_dataset() -> pd.DataFrame:
    return load_data(file_path=RAW_DATA_PATH)


@st.cache_data
def get_labeled_data(df: pd.DataFrame) -> pd.DataFrame:
    """Runs the registered model on the full dataset once, cached for reuse across tabs."""
    labels = predict_clusters(data=df, model_uri=f"models:/{REGISTERED_MODEL_NAME}/{MODEL_VERSION}")
    return labels


df = load_dataset()
num_cols = get_numeric_cols(df=df, exclude=EXCLUDE_COLS)
labels = get_labeled_data(df)

tab_overview, tab_profiles, tab_predict = st.tabs(
    ["Overview", "Cluster Profiles", "Predict a New Customer"]
)

# ---------------------------------------------------------------------
# Overview tab
# ---------------------------------------------------------------------
with tab_overview:
    st.subheader("Dataset Snapshot")
    st.dataframe(df.head(10))

    st.subheader("Cluster Sizes")
    sizes = cluster_sizes(labels)
    st.bar_chart(sizes)

# ---------------------------------------------------------------------
# Cluster Profiles tab
# ---------------------------------------------------------------------
with tab_profiles:
    st.subheader("Feature Averages by Cluster")
    profile = profile_clusters(df=df, labels=labels, num_cols=num_cols)
    st.dataframe(profile)

    st.caption(
        "Mean, median, and count for each numeric feature, grouped by cluster. "
        "Use this to interpret what distinguishes each customer segment."
    )


# ---------------------------------------------------------------------
# Predict tab
# ---------------------------------------------------------------------
with tab_predict:
    st.subheader("Assign a New Customer to a Cluster")
    st.write("Enter feature values below to see which segment a new customer falls into.")

    input_values = {}
    
    # Filter out 'session_duration' from auto-generated inputs if present
    feature_cols = [c for c in num_cols if c != 'session_duration']

    cols = st.columns(2)
    
    # 1. Ask for Average Session Duration specifically (as string or number)
    with cols[0]:
        # If your raw data uses string durations like "00:01:30" or raw numbers:
        if 'Average Session Duration' in df.columns:
            default_duration = str(df['Average Session Duration'].iloc[0])
            input_values['Average Session Duration'] = st.text_input(
                "Average Session Duration", value=default_duration
            )
        else:
            # Fallback if raw column is a number in raw df
            input_values['Average Session Duration'] = st.number_input(
                "Average Session Duration", value=60.0
            )

    # 2. Render inputs for the remaining numeric columns
    for i, col_name in enumerate(feature_cols, start=1):
        with cols[i % 2]:
            default_val = float(df[col_name].median()) if col_name in df.columns else 0.0
            input_values[col_name] = st.number_input(col_name, value=default_val)

    if st.button("Predict Cluster"):
        try:
            input_df = pd.DataFrame([input_values])
            
            # Add back excluded columns with placeholder values so schema matches training data
            for col in EXCLUDE_COLS:
                if col not in input_df.columns:
                    input_df[col] = 0

            prediction = predict_clusters(
                data=input_df, model_uri=f"models:/{REGISTERED_MODEL_NAME}/{MODEL_VERSION}"
            )
            st.success(f"Predicted cluster: {prediction.iloc[0]}")
        except Exception as e:
            logger.exception("Prediction failed in Streamlit app.")
            st.error(f"Prediction failed: {e}")