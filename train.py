"""Training script for the LSTM+Attention model."""
import argparse, os
import pandas as pd
import torch
from torch import nn, optim
from src.model import LSTMWithAttention
from src.utils import sliding_windows, to_tensor
from sklearn.model_selection import train_test_split
import json
from pathlib import Path

def train(args):
    df = pd.read_csv(args.data)
    feature_cols = [c for c in df.columns if c.startswith('feat_')]
    X, y = sliding_windows(df, seq_len=args.seq_len, feature_cols=feature_cols, target_col='target')
    X_train, X_val, y_train, y_val = train_test_split(X, y, test_size=0.2, random_state=42)
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model = LSTMWithAttention(len(feature_cols), hidden_dim=args.hidden_dim).to(device)
    opt = optim.Adam(model.parameters(), lr=args.lr)
    loss_fn = nn.MSELoss()
    Path('models').mkdir(exist_ok=True)
    best_val = float('inf')
    for epoch in range(1, args.epochs+1):
        model.train()
        xb, yb = to_tensor(X_train, y_train, device)
        preds, _ = model(xb)
        loss = loss_fn(preds, yb)
        opt.zero_grad(); loss.backward(); opt.step()
        model.eval()
        with torch.no_grad():
            xval, yval = to_tensor(X_val, y_val, device)
            vpreds, _ = model(xval)
            val_loss = loss_fn(vpreds, yval).item()
        print(f'Epoch {epoch} train_loss={loss.item():.6f} val_loss={val_loss:.6f}')
        if val_loss < best_val:
            best_val = val_loss
            torch.save(model.state_dict(), args.save_path)
    with open('models/train_history.json','w') as f:
        json.dump({'best_val': best_val}, f)
    print('Training complete. model saved to', args.save_path)

if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--data', required=True)
    p.add_argument('--seq_len', type=int, default=60)
    p.add_argument('--hidden_dim', type=int, default=64)
    p.add_argument('--epochs', type=int, default=20)
    p.add_argument('--lr', type=float, default=1e-3)
    p.add_argument('--save_path', type=str, default='models/model.pth')
    args = p.parse_args()
    train(args)
