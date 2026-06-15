import pandas as pd
import numpy as np

def prepare_features(df, scaler_path=None, fit=True, **kwargs):
    # CNN Fashion MNIST subset preparation
    # Scale pixels to [0, 1]
    y = df["label"].values.astype(np.int64)
    X = df.drop(columns=["label"]).values / 255.0
    X = X.reshape(-1, 1, 28, 28).astype(np.float32)
    return X, y
