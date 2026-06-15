import os
from pathlib import Path

# Workspace paths
BASE_DIR = Path(__file__).resolve().parent.parent.parent
DATA_DIR = BASE_DIR / "data"
MODELS_DIR = BASE_DIR / "models"

RAW_DATA_PATH = DATA_DIR / "fashion_mnist_subset.csv"
PROCESSED_DATA_PATH = DATA_DIR / "fashion_mnist_subset_processed.csv"
MODEL_PATH = MODELS_DIR / "model.pt"
SCALER_PATH = MODELS_DIR / "scaler.pkl"
TOKENIZER_PATH = MODELS_DIR / "tokenizer.pkl"
HISTORY_PATH = MODELS_DIR / "history.json"

# Hyperparameters
TASK_TYPE = "multiclass_classification"
EPOCHS = 5
BATCH_SIZE = 64
LEARNING_RATE = 0.001
HIDDEN_SIZE = 64
SEQ_LEN = 0
