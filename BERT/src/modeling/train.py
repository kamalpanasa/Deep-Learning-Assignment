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
from transformers import BertModel

class BERTClassifier(nn.Module):
    def __init__(self, num_classes=4):
        super().__init__()
        # Load locally to enforce completely offline execution if possible
        self.bert = BertModel.from_pretrained("prajjwal1/bert-tiny")
        self.fc = nn.Linear(self.bert.config.hidden_size, num_classes)
        
    def forward(self, input_ids, attention_mask):
        outputs = self.bert(input_ids=input_ids, attention_mask=attention_mask)
        cls_emb = outputs[0][:, 0, :] # CLS token embedding
        return self.fc(cls_emb)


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
    
    # Train BERT (offline/pre-trained model + custom head)
    # Check if we have pre-trained bert-tiny weights saved locally, if not download and save locally
    if not (config.MODELS_DIR / "bert-tiny").exists():
        print("Downloading and saving bert-tiny model weights locally...")
        from transformers import BertModel, BertTokenizer
        m = BertModel.from_pretrained("prajjwal1/bert-tiny")
        t = BertTokenizer.from_pretrained("prajjwal1/bert-tiny")
        m.save_pretrained(str(config.MODELS_DIR / "bert-tiny"))
        t.save_pretrained(str(config.MODELS_DIR / "bert-tiny"))
        
    # Overwrite model instantiation to load locally!
    from transformers import BertModel
    class LocalBERTClassifier(nn.Module):
        def __init__(self, num_classes=4):
            super().__init__()
            self.bert = BertModel.from_pretrained(str(config.MODELS_DIR / "bert-tiny"))
            self.fc = nn.Linear(self.bert.config.hidden_size, num_classes)
        def forward(self, input_ids, attention_mask):
            outputs = self.bert(input_ids=input_ids, attention_mask=attention_mask)
            cls_emb = outputs[0][:, 0, :]
            return self.fc(cls_emb)
            
    model = LocalBERTClassifier(num_classes=4)
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    
    input_ids = X["input_ids"]
    attention_mask = X["attention_mask"]
    
    dataset = torch.utils.data.TensorDataset(input_ids, attention_mask, torch.tensor(y))
    loader = torch.utils.data.DataLoader(dataset, batch_size=batch_size, shuffle=True)
    
    history = {"train_loss": [], "train_acc": []}
    for epoch in range(epochs):
        model.train()
        epoch_loss = 0.0
        correct = 0
        total = 0
        for b_ids, b_mask, by in loader:
            optimizer.zero_grad()
            preds = model(b_ids, b_mask)
            loss = criterion(preds, by)
            loss.backward()
            optimizer.step()
            
            epoch_loss += loss.item() * b_ids.size(0)
            correct += (preds.argmax(dim=1) == by).sum().item()
            total += b_ids.size(0)
            
        history["train_loss"].append(epoch_loss / total)
        history["train_acc"].append(correct / total)
        print(f"Epoch {epoch+1}/{epochs} - Loss: {epoch_loss/total:.4f} - Acc: {correct/total:.4f}")
        
    torch.save(model.state_dict(), config.MODEL_PATH)
    
    # Predict back
    model.eval()
    all_pred_labels = []
    with torch.no_grad():
        # Batch predictions to save memory
        for i in range(0, len(y), 128):
            b_ids = input_ids[i : i+128]
            b_mask = attention_mask[i : i+128]
            preds = model(b_ids, b_mask)
            all_pred_labels.extend(preds.argmax(dim=1).numpy())
            
    # Map back to categories
    import pickle
    with open(config.TOKENIZER_PATH / "labels_map.pkl", "rb") as f:
        labels_map = pickle.load(f)
    inv_map = {v: k for k, v in labels_map.items()}
    df["Predicted_Label"] = [inv_map[l] for l in all_pred_labels]
    df.to_csv(config.PROCESSED_DATA_PATH, index=False)
    
    with open(config.HISTORY_PATH, "w") as f:
        json.dump(history, f)

    print("Training completed. Model saved to:", config.MODEL_PATH)

if __name__ == "__main__":
    train_model()
