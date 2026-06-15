import pickle
import re
import numpy as np
import pandas as pd

def clean_text(text):
    text = str(text).lower()
    text = re.sub(r'[^a-zA-Z0-9\s]', '', text)
    return text

def prepare_features(df, tokenizer_path, seq_len=50, fit=True):
    texts = df["Text"].apply(clean_text).values
    labels = (df["Label"] == "spam").values.astype(np.float32)
    
    if fit:
        # Build vocabulary
        vocab = {"<pad>": 0, "<unk>": 1}
        word_idx = 2
        for text in texts:
            for word in text.split():
                if word not in vocab:
                    vocab[word] = word_idx
                    word_idx += 1
        with open(tokenizer_path, "wb") as f:
            pickle.dump(vocab, f)
    else:
        with open(tokenizer_path, "rb") as f:
            vocab = pickle.load(f)
            
    # Tokenize and Pad sequences
    sequences = []
    for text in texts:
        seq = [vocab.get(word, 1) for word in text.split()]
        # Pad/Truncate
        if len(seq) < seq_len:
            seq = seq + [0] * (seq_len - len(seq))
        else:
            seq = seq[:seq_len]
        sequences.append(seq)
        
    return np.array(sequences, dtype=np.int64), labels
