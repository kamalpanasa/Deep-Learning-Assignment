import pickle
import numpy as np
import pandas as pd
from transformers import BertTokenizer

def prepare_features(df, tokenizer_path=None, seq_len=64, fit=True):
    # BERT Sentence Classification using Hugging Face AutoTokenizer
    # To run completely offline, the tokenizer is loaded from a local models folder if available, 
    # otherwise downloaded from prajjwal1/bert-tiny during fit and saved locally.
    
    labels_map = {cat: i for i, cat in enumerate(df["Label"].unique())}
    if tokenizer_path and tokenizer_path.exists() and any(tokenizer_path.iterdir()):
        tokenizer = BertTokenizer.from_pretrained(str(tokenizer_path))
    else:
        tokenizer = BertTokenizer.from_pretrained("prajjwal1/bert-tiny")
        if tokenizer_path:
            tokenizer.save_pretrained(str(tokenizer_path))
            
    # Save labels mapping in tokenizer directory
    if tokenizer_path:
        with open(tokenizer_path / "labels_map.pkl", "wb") as f:
            pickle.dump(labels_map, f)
            
    texts = df["Text"].tolist()
    labels = df["Label"].map(labels_map).values.astype(np.int64)
    
    encodings = tokenizer(
        texts,
        truncation=True,
        padding="max_length",
        max_length=seq_len,
        return_tensors="pt"
    )
    
    return encodings, labels
