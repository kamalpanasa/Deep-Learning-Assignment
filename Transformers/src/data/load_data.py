import pandas as pd
from pathlib import Path

def load_raw_data(data_path):
    data_path = Path(data_path)
    if data_path.suffix == '.txt':
        with open(data_path, 'r', encoding='utf-8') as f:
            return f.read()
    else:
        return pd.read_csv(data_path)
