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
import random

class Encoder(nn.Module):
    def __init__(self, input_dim, emb_dim, hid_dim):
        super().__init__()
        self.embedding = nn.Embedding(input_dim, emb_dim)
        self.rnn = nn.GRU(emb_dim, hid_dim, batch_first=True)
    def forward(self, src):
        embedded = self.embedding(src)
        outputs, hidden = self.rnn(embedded)
        return outputs, hidden

class Decoder(nn.Module):
    def __init__(self, output_dim, emb_dim, hid_dim):
        super().__init__()
        self.embedding = nn.Embedding(output_dim, emb_dim)
        self.rnn = nn.GRU(emb_dim, hid_dim, batch_first=True)
        self.fc_out = nn.Linear(hid_dim, output_dim)
    def forward(self, input, hidden):
        embedded = self.embedding(input)
        output, hidden = self.rnn(embedded, hidden)
        prediction = self.fc_out(output.squeeze(1))
        return prediction, hidden

class Seq2Seq(nn.Module):
    def __init__(self, encoder, decoder, device):
        super().__init__()
        self.encoder = encoder
        self.decoder = decoder
        self.device = device
    def forward(self, src, trg, teacher_forcing_ratio=0.5):
        batch_size = src.shape[0]
        trg_len = trg.shape[1]
        trg_vocab_size = self.decoder.fc_out.out_features
        outputs = torch.zeros(batch_size, trg_len, trg_vocab_size).to(self.device)
        _, hidden = self.encoder(src)
        input = trg[:, 0].unsqueeze(1)
        for t in range(1, trg_len):
            output, hidden = self.decoder(input, hidden)
            outputs[:, t] = output
            teacher_force = random.random() < teacher_forcing_ratio
            top1 = output.argmax(1)
            input = trg[:, t].unsqueeze(1) if teacher_force else top1.unsqueeze(1)
        return outputs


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
    
    # Train Seq2Seq Transformer/Translator
    import pickle
    with open(config.TOKENIZER_PATH, "rb") as f:
        vocab_en, vocab_fr = pickle.load(f)
        
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    enc = Encoder(len(vocab_en), emb_dim=32, hid_dim=hidden_size)
    dec = Decoder(len(vocab_fr), emb_dim=32, hid_dim=hidden_size)
    model = Seq2Seq(enc, dec, device).to(device)
    
    criterion = nn.CrossEntropyLoss(ignore_index=0)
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
            bx, by = bx.to(device), by.to(device)
            optimizer.zero_grad()
            preds = model(bx, by)
            
            # Predict targets except start token
            loss = criterion(preds[:, 1:].reshape(-1, preds.size(-1)), by[:, 1:].reshape(-1))
            loss.backward()
            optimizer.step()
            
            epoch_loss += loss.item() * bx.size(0)
            
            mask = (by[:, 1:] != 0)
            correct += ((preds[:, 1:].argmax(dim=-1) == by[:, 1:]) & mask).sum().item()
            total += mask.sum().item()
            
        history["train_loss"].append(epoch_loss / len(X))
        history["train_acc"].append(correct / total if total > 0 else 0)
        print(f"Epoch {epoch+1}/{epochs} - Loss: {epoch_loss/len(X):.4f} - Accuracy: {correct/total if total > 0 else 0:.4f}")
        
    torch.save(model.state_dict(), config.MODEL_PATH)
    
    # Save predictions as translated French
    model.eval()
    inv_vocab_fr = {v: k for k, v in vocab_fr.items()}
    pred_texts = []
    with torch.no_grad():
        for i in range(len(X)):
            bx = torch.tensor(X[i:i+1]).to(device)
            # trg with start token and padding
            by_dummy = torch.zeros(1, seq_len, dtype=torch.long).to(device)
            by_dummy[0, 0] = 2 # <sos>
            preds_seq = model(bx, by_dummy, teacher_forcing_ratio=0.0)
            pred_idx = preds_seq[0].argmax(dim=-1).numpy()
            
            words = []
            for idx in pred_idx[1:]:
                w = inv_vocab_fr.get(idx, "")
                if w in ["<eos>", "<pad>"]:
                    break
                words.append(w)
            pred_texts.append(" ".join(words))
            
    df["Predicted_French"] = pred_texts
    df.to_csv(config.PROCESSED_DATA_PATH, index=False)
    
    with open(config.HISTORY_PATH, "w") as f:
        json.dump(history, f)

    print("Training completed. Model saved to:", config.MODEL_PATH)

if __name__ == "__main__":
    train_model()
