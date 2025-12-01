import numpy as np
import torch

def sliding_windows(df, seq_len=60, feature_cols=None, target_col='target'):
    X, y = [], []
    arr = df[feature_cols + [target_col]].values if feature_cols else df.values
    for i in range(len(arr) - seq_len):
        X.append(arr[i:i+seq_len, :len(feature_cols)])
        y.append(arr[i+seq_len-1, -1])  # predict next-step target at last time
    return np.array(X), np.array(y)

def to_tensor(x, y, device='cpu'):
    x = torch.tensor(x, dtype=torch.float32).to(device)
    y = torch.tensor(y, dtype=torch.float32).to(device)
    return x, y
