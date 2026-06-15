import numpy as np
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report

def evaluate_model(y_true, y_pred):
    # Class labels conversion from sigmoid output
    y_pred_labels = (y_pred > 0.5).astype(int)
    y_true_labels = y_true.astype(int)
    
    acc = accuracy_score(y_true_labels, y_pred_labels)
    cm = confusion_matrix(y_true_labels, y_pred_labels)
    rep = classification_report(y_true_labels, y_pred_labels, output_dict=True)
    
    return {
        "accuracy": float(acc),
        "confusion_matrix": cm.tolist(),
        "precision": float(rep["1"]["precision"]) if "1" in rep else float(rep["1.0"]["precision"]) if "1.0" in rep else 0.0,
        "recall": float(rep["1"]["recall"]) if "1" in rep else float(rep["1.0"]["recall"]) if "1.0" in rep else 0.0,
        "f1_score": float(rep["1"]["f1-score"]) if "1" in rep else float(rep["1.0"]["f1-score"]) if "1.0" in rep else 0.0
    }
