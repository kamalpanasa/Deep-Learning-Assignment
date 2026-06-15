import streamlit as st
import sys
import time
from pathlib import Path

sys.path.append(str(Path(__file__).resolve().parent.parent.parent))

from src.utils import config
from src.modeling.train import train_model

st.set_page_config(page_title="Sent_Ana_LSTM - Model Analysis & Tuning", layout="wide")

st.title("⚙️ Model Analysis & Retrainer")
st.write("Tune learning hyperparameters and retrain the deep learning model locally on-the-fly.")

st.sidebar.subheader("🛠️ Hyperparameters Selection")
epochs = st.sidebar.slider("Epochs", min_value=1, max_value=50, value=config.EPOCHS)
lr = st.sidebar.select_slider("Learning Rate", options=[0.1, 0.05, 0.01, 0.005, 0.001, 0.0001], value=config.LEARNING_RATE)
batch_size = st.sidebar.selectbox("Batch Size", options=[16, 32, 64, 128], index=[16, 32, 64, 128].index(config.BATCH_SIZE))
hidden_size = st.sidebar.slider("Hidden/Embedding Dimension Size", min_value=8, max_value=256, value=config.HIDDEN_SIZE, step=8)

seq_len_widget = None
if config.SEQ_LEN > 0:
    seq_len_widget = st.sidebar.slider("Sequence Length", min_value=5, max_value=100, value=config.SEQ_LEN)
else:
    seq_len_widget = 0

if st.button("🚀 Retrain Model Now"):
    progress_bar = st.progress(0)
    status_text = st.empty()
    
    status_text.text("Initializing and loading dataset...")
    progress_bar.progress(20)
    time.sleep(0.5)
    
    status_text.text("Preparing features and cleaning data...")
    progress_bar.progress(40)
    time.sleep(0.5)
    
    status_text.text(f"Compiling and training model for {epochs} epochs on local CPU...")
    progress_bar.progress(60)
    
    try:
        # Run training pipeline
        train_model(epochs=epochs, lr=lr, batch_size=batch_size, hidden_size=hidden_size, seq_len=seq_len_widget)
        
        status_text.text("Training completed successfully! Saving weights and evaluation indexes...")
        progress_bar.progress(100)
        st.success("Model retrained and weights updated in models/ directory!")
    except Exception as e:
        st.error(f"Training failed: {str(e)}")
else:
    st.info("Adjust hyperparameters in the left sidebar and click 'Retrain Model Now' to launch the training run.")
