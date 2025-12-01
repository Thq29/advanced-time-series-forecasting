"""Evaluate saved model and compute RMSE, MAE, Directional Accuracy."""
import argparse
import pandas as pd
import numpy as np
import torch
from src.model import LSTMWithAttention
from src.utils import sliding_windows, to_tensor
from sklearn.metrics import mean_squared_error, mean_absolute_error
import json
from pathlib import Path

def directional_accuracy(y_true, y_pred):
    return np.mean((np.sign(y_true[1:] - y_true[:-1]) == np.sign(y_pred[1:] - y_pred[:-1])).astype(float))

def evaluate(args):
    df = pd.read_csv(args.data)
    feature_cols = [c for c in df.columns if c.startswith('feat_')]
    X, y = sliding_windows(df, seq_len=args.seq_len, feature_cols=feature_cols, target_col='target')
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model = LSTMWithAttention(len(feature_cols)).to(device)
    model.load_state_dict(torch.load(args.model, map_location=device))
    model.eval()
    xb, yb = to_tensor(X, y, device)
    with torch.no_grad():
        preds, _ = model(xb)
        preds = preds.cpu().numpy()
        y_true = yb.cpu().numpy()
    rmse = mean_squared_error(y_true, preds, squared=False)
    mae = mean_absolute_error(y_true, preds)
    da = directional_accuracy(y_true, preds)
    Path('results').mkdir(exist_ok=True)
    metrics = {'rmse': rmse, 'mae': mae, 'directional_accuracy': float(da)}
    with open(args.results, 'w') as f:
        json.dump(metrics, f, indent=2)
    print('Metrics:', metrics)

if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--data', required=True)
    p.add_argument('--model', required=True)
    p.add_argument('--seq_len', type=int, default=60)
    p.add_argument('--results', type=str, default='results/metrics.json')
    args = p.parse_args()
    evaluate(args)
