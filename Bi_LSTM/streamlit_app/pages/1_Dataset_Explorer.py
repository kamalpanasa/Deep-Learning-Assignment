import streamlit as st
import sys
import pandas as pd
import numpy as np
from pathlib import Path

sys.path.append(str(Path(__file__).resolve().parent.parent.parent))

from src.utils import config
from src.data.load_data import load_raw_data

st.set_page_config(page_title="Bi_LSTM - Dataset Explorer", layout="wide")

st.title("📂 Dataset Explorer")
st.write("Explore the raw, offline dataset `human_activity_recognition.csv` stored locally in this workspace.")

data = load_raw_data(config.RAW_DATA_PATH)

if isinstance(data, str):
    st.subheader("Raw Text File Contents (Shakespeare)")
    st.text_area("File preview (first 2000 chars)", data[:2000], height=400)
    st.metric("Total characters", len(data))
else:
    st.subheader("Dataset Summary Statistics")
    col1, col2, col3 = st.columns(3)
    col1.metric("Rows", data.shape[0])
    col2.metric("Columns", data.shape[1])
    col3.metric("Null Values", data.isnull().sum().sum())
    
    st.dataframe(data.head(100), use_container_width=True)
    
    st.subheader("Feature Distributions")
    num_cols = data.select_dtypes(include=[np.number]).columns.tolist()
    if num_cols:
        selected_col = st.selectbox("Select column to visualize", num_cols)
        import plotly.express as px
        fig = px.histogram(data, x=selected_col, template="plotly_dark", title=f"Distribution of {selected_col}")
        fig.update_layout(paper_bgcolor='rgba(0,0,0,0)', plot_bgcolor='rgba(0,0,0,0)')
        st.plotly_chart(fig, use_container_width=True)
    else:
        st.write("No numeric columns available to plot.")
