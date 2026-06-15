import numpy as np

def evaluate_model(y_true, y_pred):
    # Simple word level matching accuracy
    y_pred_idx = np.argmax(y_pred, axis=-1)
    # Ignore <pad> token index 0
    mask = (y_true != 0)
    match = (y_true == y_pred_idx) & mask
    accuracy = match.sum() / mask.sum() if mask.sum() > 0 else 0.0
    
    return {
        "accuracy": float(accuracy)
    }
