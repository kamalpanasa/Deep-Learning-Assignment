import pickle
import numpy as np

def prepare_features(text, tokenizer_path, seq_len=64, fit=True):
    # Character-level GPT
    if fit:
        chars = sorted(list(set(text)))
        char_to_idx = {ch: i for i, ch in enumerate(chars)}
        idx_to_char = {i: ch for i, ch in enumerate(chars)}
        with open(tokenizer_path, "wb") as f:
            pickle.dump((char_to_idx, idx_to_char), f)
    else:
        with open(tokenizer_path, "rb") as f:
            char_to_idx, idx_to_char = pickle.load(f)
            
    # Encode text
    encoded = np.array([char_to_idx.get(c, 0) for c in text], dtype=np.int64)
    
    # Create input target pairs of length seq_len
    num_samples = (len(encoded) - 1) // seq_len
    X = []
    y = []
    
    for i in range(num_samples):
        start = i * seq_len
        X.append(encoded[start : start + seq_len])
        y.append(encoded[start + 1 : start + seq_len + 1])
        
    return np.array(X, dtype=np.int64), np.array(y, dtype=np.int64)
