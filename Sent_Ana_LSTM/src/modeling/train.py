import sys
import json
import torch
import torch.nn as nn
import pandas as pd
from pathlib import Path

# Add root folder to sys.path
sys.path.append(str(Path(__file__).resolve().parent.parent.parent))

from src.utils import config
from src.data.load_data import load_raw_data
from src.data.clean_data import clean_data
from src.features.build_features import prepare_features

import torch
import torch.nn as nn

class SentimentLSTM(nn.Module):
    def __init__(self, vocab_size, embed_dim=32, hidden_dim=32):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, embed_dim, padding_idx=0)
        self.lstm = nn.LSTM(embed_dim, hidden_dim, batch_first=True)
        self.fc = nn.Linear(hidden_dim, 1)
        self.sigmoid = nn.Sigmoid()
        
    def forward(self, x):
        embedded = self.embedding(x)
        out, _ = self.lstm(embedded)
        return self.sigmoid(self.fc(out[:, -1, :]))


def train_model(epochs=config.EPOCHS, lr=config.LEARNING_RATE, batch_size=config.BATCH_SIZE, hidden_size=config.HIDDEN_SIZE, seq_len=config.SEQ_LEN):
    print("Loading data...")
    df = load_raw_data(config.RAW_DATA_PATH)
    df = clean_data(df)
    
    print("Preparing features...")
    # BERT uses special folder for tokenizer, create if not exist
    if config.TASK_TYPE == "bert_classification":
        config.TOKENIZER_PATH.mkdir(parents=True, exist_ok=True)
        
    X, y = prepare_features(df, config.TOKENIZER_PATH if config.TASK_TYPE in ["text_classification", "translation", "bert_classification", "text_generation"] else config.SCALER_PATH, seq_len=seq_len, fit=True)
    
    print("Training model...")
    
    # Train Text Classifier
    import pickle
    with open(config.TOKENIZER_PATH, "rb") as f:
        vocab = pickle.load(f)
        
    model = SentimentLSTM(len(vocab), embed_dim=32, hidden_dim=hidden_size)
    criterion = nn.BCELoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    
    dataset = torch.utils.data.TensorDataset(torch.tensor(X), torch.tensor(y).unsqueeze(1))
    loader = torch.utils.data.DataLoader(dataset, batch_size=batch_size, shuffle=True)
    
    history = {"train_loss": [], "train_acc": []}
    for epoch in range(epochs):
        model.train()
        epoch_loss = 0.0
        correct = 0
        total = 0
        for bx, by in loader:
            optimizer.zero_grad()
            preds = model(bx)
            loss = criterion(preds, by)
            loss.backward()
            optimizer.step()
            
            epoch_loss += loss.item() * bx.size(0)
            correct += ((preds > 0.5) == by).sum().item()
            total += bx.size(0)
            
        history["train_loss"].append(epoch_loss / total)
        history["train_acc"].append(correct / total)
        print(f"Epoch {epoch+1}/{epochs} - Loss: {epoch_loss/total:.4f} - Acc: {correct/total:.4f}")
        
    torch.save(model.state_dict(), config.MODEL_PATH)
    
    model.eval()
    with torch.no_grad():
        all_preds = model(torch.tensor(X)).numpy().flatten()
        
    df["Predicted_Prob"] = all_preds
    df["Predicted_Class"] = (all_preds > 0.5).astype(int)
    df.to_csv(config.PROCESSED_DATA_PATH, index=False)
    
    with open(config.HISTORY_PATH, "w") as f:
        json.dump(history, f)

    print("Training completed. Model saved to:", config.MODEL_PATH)

if __name__ == "__main__":
    train_model()
