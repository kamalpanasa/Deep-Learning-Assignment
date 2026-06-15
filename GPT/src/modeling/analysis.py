import numpy as np

def evaluate_model(y_true, y_pred):
    # y_pred is logits shape: [N * seq_len, vocab_size]
    # y_true is flat: [N * seq_len]
    # cross entropy loss and perplexity
    y_pred_idx = np.argmax(y_pred, axis=-1)
    accuracy = np.mean(y_true == y_pred_idx)
    return {
        "accuracy": float(accuracy)
    }
