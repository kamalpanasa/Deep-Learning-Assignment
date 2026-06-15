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

class CNNModel(nn.Module):
    def __init__(self, num_classes=10):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(1, 8, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2), # 14x14
            nn.Conv2d(8, 16, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2)  # 7x7
        )
        self.classifier = nn.Sequential(
            nn.Linear(16 * 7 * 7, 64),
            nn.ReLU(),
            nn.Linear(64, num_classes)
        )
    def forward(self, x):
        x = self.features(x)
        x = x.view(x.size(0), -1)
        return self.classifier(x)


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
    
    # Train CNN
    model = CNNModel(10)
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    
    dataset = torch.utils.data.TensorDataset(torch.tensor(X), torch.tensor(y))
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
            correct += (preds.argmax(dim=1) == by).sum().item()
            total += bx.size(0)
            
        history["train_loss"].append(epoch_loss / total)
        history["train_acc"].append(correct / total)
        print(f"Epoch {epoch+1}/{epochs} - Loss: {epoch_loss/total:.4f} - Acc: {correct/total:.4f}")
        
    torch.save(model.state_dict(), config.MODEL_PATH)
    
    model.eval()
    with torch.no_grad():
        all_preds = model(torch.tensor(X)).argmax(dim=1).numpy()
        
    df["Predicted_Label"] = all_preds
    df.to_csv(config.PROCESSED_DATA_PATH, index=False)
    
    with open(config.HISTORY_PATH, "w") as f:
        json.dump(history, f)

    print("Training completed. Model saved to:", config.MODEL_PATH)

if __name__ == "__main__":
    train_model()
