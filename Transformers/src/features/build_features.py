import pickle
import numpy as np
import pandas as pd

def prepare_features(df, tokenizer_path, seq_len=15, fit=True):
    # Seq2Seq English to French translation pairs
    english_texts = df["English"].str.lower().values
    french_texts = df["French"].str.lower().values
    
    if fit:
        vocab_en = {"<pad>": 0, "<unk>": 1, "<sos>": 2, "<eos>": 3}
        vocab_fr = {"<pad>": 0, "<unk>": 1, "<sos>": 2, "<eos>": 3}
        
        idx_en, idx_fr = 4, 4
        for en, fr in zip(english_texts, french_texts):
            for word in en.split():
                if word not in vocab_en:
                    vocab_en[word] = idx_en
                    idx_en += 1
            for word in fr.split():
                if word not in vocab_fr:
                    vocab_fr[word] = idx_fr
                    idx_fr += 1
                    
        with open(tokenizer_path, "wb") as f:
            pickle.dump((vocab_en, vocab_fr), f)
    else:
        with open(tokenizer_path, "rb") as f:
            vocab_en, vocab_fr = pickle.load(f)
            
    # Tokenize & pad
    X, y = [], []
    for en, fr in zip(english_texts, french_texts):
        # Eng sequence
        seq_en = [2] + [vocab_en.get(w, 1) for w in en.split()] + [3]
        if len(seq_en) < seq_len:
            seq_en = seq_en + [0] * (seq_len - len(seq_en))
        else:
            seq_en = seq_en[:seq_len]
            
        # Fre sequence
        seq_fr = [2] + [vocab_fr.get(w, 1) for w in fr.split()] + [3]
        if len(seq_fr) < seq_len:
            seq_fr = seq_fr + [0] * (seq_len - len(seq_fr))
        else:
            seq_fr = seq_fr[:seq_len]
            
        X.append(seq_en)
        y.append(seq_fr)
        
    return np.array(X, dtype=np.int64), np.array(y, dtype=np.int64)
