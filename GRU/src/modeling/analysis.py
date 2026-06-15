import numpy as np
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score

def evaluate_model(y_true, y_pred):
    # Flattens arrays
    yt = y_true.flatten()
    yp = y_pred.flatten()
    
    mse = mean_squared_error(yt, yp)
    mae = mean_absolute_error(yt, yp)
    r2 = r2_score(yt, yp)
    
    return {
        "mse": float(mse),
        "mae": float(mae),
        "r2": float(r2)
    }
