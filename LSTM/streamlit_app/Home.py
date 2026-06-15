import streamlit as st
import sys
import pandas as pd
from pathlib import Path

# Add project root to python path
sys.path.append(str(Path(__file__).resolve().parent.parent))

st.set_page_config(
    page_title="LSTM Model Dashboard",
    page_icon="🤖",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Dark glassmorphism header styling
st.markdown(
    """
    <style>
    .main {
        background: linear-gradient(135deg, #121214 0%, #1e1e24 100%);
        color: #f1f1f1;
    }
    .title-card {
        background: rgba(255, 255, 255, 0.03);
        border: 1px solid rgba(255, 255, 255, 0.05);
        border-radius: 12px;
        padding: 24px;
        backdrop-filter: blur(10px);
        margin-bottom: 24px;
    }
    </style>
    """,
    unsafe_allow_html=True
)

st.markdown(
    '<div class="title-card"><h1>🤖 Standardized Deep Learning: LSTM Workspace</h1>'
    '<p style="color: #bbb; font-size: 1.1rem;">Welcome to the interactive model analysis, retraining, and results playground for the LSTM architecture.</p></div>',
    unsafe_allow_html=True
)

col1, col2 = st.columns([2, 1])

with col1:
    st.subheader("📌 Project Overview")
    st.write("**Architecture/Task:** LSTM")
    st.write("**Description:** Characterized by its identical directory layout, standard coding architecture, and local offline training execution.")
    st.write("**Target Dataset:** `google_stock_price.csv`")
    
    st.info("**Repository Feature Details:**")
    st.markdown("- **Feature Extraction:** Google Close stock price scaled using MinMaxScaler and windowed into sequences of 30")
    st.markdown("- **Model Architecture:** Long Short-Term Memory (LSTM) network to predict the next stock price step")
    st.markdown("- **Metrics Profile:** MSE, MAE, R2 Score, Actual vs. Forecasted stock price plot")

with col2:
    st.subheader("📂 Modular Directory Layout")
    st.code(
        """LSTM/
├── data/
│   ├── google_stock_price.csv
│   └── google_stock_price_processed.csv
├── models/
│   └── model.pt
└── src/
    ├── data/
    │   ├── load_data.py
    │   └── clean_data.py
    ├── features/
    │   └── build_features.py
    ├── modeling/
    │   ├── train.py
    │   └── analysis.py
    ├── utils/
    │   └── config.py
    └── visualization/
        └── plots.py
"""
    )
