import numpy as np
from sklearn.metrics import accuracy_score, confusion_matrix

def evaluate_model(y_true, y_pred):
    y_pred_labels = np.argmax(y_pred, axis=1)
    y_true_labels = y_true.astype(int)
    
    acc = accuracy_score(y_true_labels, y_pred_labels)
    cm = confusion_matrix(y_true_labels, y_pred_labels)
    
    return {
        "accuracy": float(acc),
        "confusion_matrix": cm.tolist()
    }
