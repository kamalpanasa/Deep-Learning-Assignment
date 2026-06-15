import pickle
import numpy as np
import pandas as pd
from sklearn.preprocessing import MinMaxScaler

def prepare_features(df, scaler_path, seq_len=12, fit=True):
    # Time Series windowing (Milk, Stock, or Energy)
    # Find value column name (all except date)
    val_col = [c for c in df.columns if c not in ["Month", "Date", "Datetime"]][0]
    series = df[val_col].values.reshape(-1, 1).astype(np.float32)
    
    if fit:
        scaler = MinMaxScaler()
        series_scaled = scaler.fit_transform(series)
        with open(scaler_path, "wb") as f:
            pickle.dump(scaler, f)
    else:
        with open(scaler_path, "rb") as f:
            scaler = pickle.load(f)
        series_scaled = scaler.transform(series)
        
    # Create windowed data
    X, y = [], []
    for i in range(len(series_scaled) - seq_len):
        X.append(series_scaled[i : i + seq_len])
        y.append(series_scaled[i + seq_len])
        
    return np.array(X, dtype=np.float32), np.array(y, dtype=np.float32)
