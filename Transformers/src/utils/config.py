import os
from pathlib import Path

# Workspace paths
BASE_DIR = Path(__file__).resolve().parent.parent.parent
DATA_DIR = BASE_DIR / "data"
MODELS_DIR = BASE_DIR / "models"

RAW_DATA_PATH = DATA_DIR / "english_french_pairs.csv"
PROCESSED_DATA_PATH = DATA_DIR / "english_french_pairs_processed.csv"
MODEL_PATH = MODELS_DIR / "model.pt"
SCALER_PATH = MODELS_DIR / "scaler.pkl"
TOKENIZER_PATH = MODELS_DIR / "tokenizer.pkl"
HISTORY_PATH = MODELS_DIR / "history.json"

# Hyperparameters
TASK_TYPE = "translation"
EPOCHS = 15
BATCH_SIZE = 32
LEARNING_RATE = 0.005
HIDDEN_SIZE = 64
SEQ_LEN = 15
