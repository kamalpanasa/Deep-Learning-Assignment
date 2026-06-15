import pandas as pd

def clean_data(df):
    if isinstance(df, str):
        return df
    
    # Drop rows where critical columns are null
    cleaned_df = df.dropna().reset_index(drop=True)
    return cleaned_df
