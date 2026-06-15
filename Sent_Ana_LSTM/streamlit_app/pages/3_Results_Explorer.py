import streamlit as st
import sys
import json
import numpy as np
import pandas as pd
import torch
from pathlib import Path

sys.path.append(str(Path(__file__).resolve().parent.parent.parent))

from src.utils import config
from src.data.load_data import load_raw_data
from src.features.build_features import prepare_features
from src.modeling.analysis import evaluate_model
from src.visualization.plots import plot_training_history, plot_accuracy_history, plot_confusion_matrix, plot_predictions

st.set_page_config(page_title="Sent_Ana_LSTM - Results & Playground", layout="wide")

st.title("📊 Results & Evaluation Explorer")

if not config.HISTORY_PATH.exists() or not config.MODEL_PATH.exists():
    st.warning("⚠️ Model has not been trained yet. Please run training inside pages/2_Model_Analysis.py first!")
    st.stop()

# Load training history
with open(config.HISTORY_PATH, "r") as f:
    history = json.load(f)

# Display Loss and Accuracy curves
col1, col2 = st.columns(2)
with col1:
    fig_loss = plot_training_history(history)
    st.plotly_chart(fig_loss, use_container_width=True)
with col2:
    fig_acc = plot_accuracy_history(history)
    if fig_acc:
        st.plotly_chart(fig_acc, use_container_width=True)
    else:
        st.info("Accuracy tracking not applicable/available for this training profile.")

# Load processed data
df_processed = pd.read_csv(config.PROCESSED_DATA_PATH)

st.subheader("🎯 Evaluation Summary Metrics")

task_type = config.TASK_TYPE

if task_type in ["binary_classification", "text_classification"]:
    # Binary classification
    y_true = df_processed["Exited" if task_type == "binary_classification" else "Label"]
    if task_type == "text_classification":
        y_true = (y_true == "spam").astype(int)
    y_prob = df_processed["Predicted_Prob"].values
    
    metrics = evaluate_model(y_true.values, y_prob)
    
    col1, col2, col3, col4 = st.columns(4)
    col1.metric("Accuracy", f"{metrics['accuracy']:.4%}")
    col2.metric("Precision", f"{metrics['precision']:.4%}")
    col3.metric("Recall", f"{metrics['recall']:.4%}")
    col4.metric("F1-Score", f"{metrics['f1_score']:.4%}")
    
    # Plot CM
    fig_cm = plot_confusion_matrix(metrics["confusion_matrix"], ["Negative", "Positive"])
    st.plotly_chart(fig_cm, use_container_width=True)

elif task_type in ["multiclass_classification", "bert_classification", "sequence_classification"]:
    # Multi-class
    if task_type == "multiclass_classification":
        y_true = df_processed["label"].values
        y_pred = df_processed["Predicted_Label"].values
        classes = [str(i) for i in range(10)]
    elif task_type == "bert_classification":
        y_true = df_processed["Label"].values
        y_pred = df_processed["Predicted_Label"].values
        classes = sorted(list(df_processed["Label"].unique()))
        
        labels_map = {cat: i for i, cat in enumerate(classes)}
        y_true = np.array([labels_map[c] for c in y_true])
        y_pred = np.array([labels_map[c] for c in y_pred])
    else: # sequence_classification
        y_true = df_processed["Activity"].values
        y_pred = df_processed["Predicted_Activity"].values
        classes = ["Walking", "Jogging", "Standing", "Sitting", "Lying"]
        
    # Convert scalar labels to dummy logits for evaluation script compatibility
    from sklearn.preprocessing import OneHotEncoder
    ohe = OneHotEncoder(sparse_output=False, categories=[list(range(len(classes)))])
    y_pred_ohe = ohe.fit_transform(y_pred.reshape(-1, 1))
    
    metrics = evaluate_model(y_true, y_pred_ohe)
    st.metric("Test Accuracy", f"{metrics['accuracy']:.4%}")
    
    fig_cm = plot_confusion_matrix(metrics["confusion_matrix"], classes)
    st.plotly_chart(fig_cm, use_container_width=True)

elif task_type == "time_series":
    val_col = [c for c in df_processed.columns if c not in ["Month", "Date", "Datetime"] and not c.startswith("Predicted_")][0]
    pred_col = "Predicted_" + val_col
    
    y_true = df_processed[val_col].values[config.SEQ_LEN:]
    y_pred = df_processed[pred_col].values[config.SEQ_LEN:]
    
    metrics = evaluate_model(y_true, y_pred)
    
    col1, col2, col3 = st.columns(3)
    col1.metric("Mean Squared Error (MSE)", f"{metrics['mse']:.4f}")
    col2.metric("Mean Absolute Error (MAE)", f"{metrics['mae']:.4f}")
    col3.metric("R2 Score", f"{metrics['r2']:.4f}")
    
    fig_preds = plot_predictions(y_true, y_pred, title=f"Actual vs. Predicted {val_col}")
    st.plotly_chart(fig_preds, use_container_width=True)

elif task_type == "translation":
    st.subheader("Sample Translations")
    st.dataframe(df_processed[["English", "French", "Predicted_French"]].head(50), use_container_width=True)

elif task_type == "text_generation":
    st.subheader("Sample Generated Text")
    sample_text = df_processed["Sample_Generated_Text"].iloc[0]
    st.text_area("Completed Shakespeare text sample", sample_text, height=300)
