import pickle
import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split

def prepare_features(df, scaler_path, fit=True, **kwargs):
    # Customer Churn Dataset preparation
    # Drop CustomerId, Surname, and target Exited
    X = df.drop(columns=["CustomerId", "Surname", "Exited"])
    y = df["Exited"].values.astype(np.float32)
    
    # One-hot encoding for Geography and Gender
    X = pd.get_dummies(X, columns=["Geography", "Gender"], drop_first=True)
    cols = X.columns
    X = X.values.astype(np.float32)
    
    if fit:
        scaler = StandardScaler()
        X_scaled = scaler.fit_transform(X)
        with open(scaler_path, "wb") as f:
            pickle.dump((scaler, list(cols)), f)
    else:
        with open(scaler_path, "rb") as f:
            scaler, train_cols = pickle.load(f)
        # Ensure column alignment
        X_df = pd.DataFrame(X, columns=cols)
        # Reindex to match train columns, fill with 0
        X_df = X_df.reindex(columns=train_cols, fill_value=0)
        X_scaled = scaler.transform(X_df.values)
        
    return X_scaled, y
