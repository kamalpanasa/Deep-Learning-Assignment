import streamlit as st
import sys
import pandas as pd
from pathlib import Path

# Add project root to python path
sys.path.append(str(Path(__file__).resolve().parent.parent))

st.set_page_config(
    page_title="Sent_Ana_LSTM Model Dashboard",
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
    '<div class="title-card"><h1>🤖 Standardized Deep Learning: Sent_Ana_LSTM Workspace</h1>'
    '<p style="color: #bbb; font-size: 1.1rem;">Welcome to the interactive model analysis, retraining, and results playground for the Sent_Ana_LSTM architecture.</p></div>',
    unsafe_allow_html=True
)

col1, col2 = st.columns([2, 1])

with col1:
    st.subheader("📌 Project Overview")
    st.write("**Architecture/Task:** Sent_Ana_LSTM")
    st.write("**Description:** Characterized by its identical directory layout, standard coding architecture, and local offline training execution.")
    st.write("**Target Dataset:** `sms_spam.csv`")
    
    st.info("**Repository Feature Details:**")
    st.markdown("- **Feature Extraction:** SMS text messages tokenized, mapped to vocabulary indices, and padded to sequence length 50")
    st.markdown("- **Model Architecture:** Embedding layer + LSTM network + Sigmoid output for spam classification")
    st.markdown("- **Metrics Profile:** Loss, Binary Classification Accuracy, Confusion Matrix, Classification Report")

with col2:
    st.subheader("📂 Modular Directory Layout")
    st.code(
        """Sent_Ana_LSTM/
├── data/
│   ├── sms_spam.csv
│   └── sms_spam_processed.csv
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
