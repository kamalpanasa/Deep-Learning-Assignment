import plotly.graph_objects as go
import plotly.express as px
import pandas as pd
import numpy as np

def plot_training_history(history):
    fig = go.Figure()
    epochs = list(range(1, len(history['train_loss']) + 1))
    
    fig.add_trace(go.Scatter(x=epochs, y=history['train_loss'], name='Train Loss', line=dict(color='#ff4b4b', width=2)))
    if 'val_loss' in history:
        fig.add_trace(go.Scatter(x=epochs, y=history['val_loss'], name='Val Loss', line=dict(color='#00f0ff', width=2)))
        
    fig.update_layout(
        title='Training Loss History',
        xaxis_title='Epoch',
        yaxis_title='Loss',
        template='plotly_dark',
        paper_bgcolor='rgba(0,0,0,0)',
        plot_bgcolor='rgba(0,0,0,0)',
        margin=dict(l=40, r=40, t=40, b=40)
    )
    return fig

def plot_accuracy_history(history):
    if 'train_acc' not in history:
        return None
    fig = go.Figure()
    epochs = list(range(1, len(history['train_acc']) + 1))
    
    fig.add_trace(go.Scatter(x=epochs, y=history['train_acc'], name='Train Acc', line=dict(color='#ff4b4b', width=2)))
    if 'val_acc' in history:
        fig.add_trace(go.Scatter(x=epochs, y=history['val_acc'], name='Val Acc', line=dict(color='#00f0ff', width=2)))
        
    fig.update_layout(
        title='Training Accuracy History',
        xaxis_title='Epoch',
        yaxis_title='Accuracy',
        template='plotly_dark',
        paper_bgcolor='rgba(0,0,0,0)',
        plot_bgcolor='rgba(0,0,0,0)',
        margin=dict(l=40, r=40, t=40, b=40)
    )
    return fig

def plot_confusion_matrix(cm, labels):
    fig = px.imshow(
        cm, 
        text_auto=True, 
        aspect="auto", 
        labels=dict(x="Predicted Label", y="True Label", color="Count"),
        x=labels, 
        y=labels,
        color_continuous_scale="Reds"
    )
    fig.update_layout(
        title='Confusion Matrix',
        template='plotly_dark',
        paper_bgcolor='rgba(0,0,0,0)',
        plot_bgcolor='rgba(0,0,0,0)'
    )
    return fig

def plot_predictions(y_true, y_pred, title="Actual vs. Predicted"):
    fig = go.Figure()
    indices = list(range(len(y_true)))
    
    fig.add_trace(go.Scatter(x=indices, y=y_true, name='Actual', line=dict(color='#00f0ff', width=1.5)))
    fig.add_trace(go.Scatter(x=indices, y=y_pred, name='Predicted', line=dict(color='#ff4b4b', width=1.5, dash='dash')))
    
    fig.update_layout(
        title=title,
        xaxis_title='Sample Index / Time Step',
        yaxis_title='Value',
        template='plotly_dark',
        paper_bgcolor='rgba(0,0,0,0)',
        plot_bgcolor='rgba(0,0,0,0)',
        margin=dict(l=40, r=40, t=40, b=40)
    )
    return fig
