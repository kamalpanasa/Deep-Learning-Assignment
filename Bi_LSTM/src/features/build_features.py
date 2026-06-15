import pickle
import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler

def prepare_features(df, scaler_path, seq_len=10, fit=True):
    # HAR multi-sensor sequences. Columns: sensor_0..19, Activity
    X = df.drop(columns=["Activity"])
    y = df["Activity"].values.astype(np.int64)
    
    cols = X.columns
    X_val = X.values.astype(np.float32)
    
    if fit:
        scaler = StandardScaler()
        X_scaled = scaler.fit_transform(X_val)
        with open(scaler_path, "wb") as f:
            pickle.dump(scaler, f)
    else:
        with open(scaler_path, "rb") as f:
            scaler = pickle.load(f)
        X_scaled = scaler.transform(X_val)
        
    # Chunk into sequences of size seq_len
    # Ensure divisible by seq_len
    num_samples = len(X_scaled) // seq_len
    X_seq = []
    y_seq = []
    
    for i in range(num_samples):
        X_seq.append(X_scaled[i*seq_len : (i+1)*seq_len])
        # Use mode label of sequence or label of last element in sequence
        y_seq.append(y[(i+1)*seq_len - 1])
        
    return np.array(X_seq, dtype=np.float32), np.array(y_seq, dtype=np.int64)
