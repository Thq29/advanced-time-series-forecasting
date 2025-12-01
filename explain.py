"""Explainability script: demonstrates Integrated Gradients (Captum) and SHAP (if available)."""
import argparse
import pandas as pd
import numpy as np
import torch
from src.model import LSTMWithAttention
from src.utils import sliding_windows, to_tensor
from pathlib import Path

def run_ig(model, x_sample, device):
    try:
        from captum.attr import IntegratedGradients
    except Exception:
        print('Captum not installed; skip IG.')
        return None
    model.eval()
    ig = IntegratedGradients(model)
    x = x_sample.unsqueeze(0).to(device)
    attr, _ = ig.attribute(x, target=None, return_convergence_delta=True)
    return attr.detach().cpu().numpy()

def run_shap(model, x_sample, device):
    try:
        import shap
    except Exception:
        print('shap not installed; skip SHAP.')
        return None
    # A basic wrapper for deep explainer — assumes small samples and CPU
    def f(x):
        model.eval()
        with torch.no_grad():
            x_t = torch.tensor(x, dtype=torch.float32).to(device)
            y, _ = model(x_t)
            return y.cpu().numpy()
    explainer = shap.KernelExplainer(f, x_sample.numpy())
    shap_vals = explainer.shap_values(x_sample.numpy(), nsamples=50)
    return shap_vals

def explain(args):
    df = pd.read_csv(args.data)
    feature_cols = [c for c in df.columns if c.startswith('feat_')]
    X, y = sliding_windows(df, seq_len=args.seq_len, feature_cols=feature_cols, target_col='target')
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model = LSTMWithAttention(len(feature_cols)).to(device)
    model.load_state_dict(torch.load(args.model, map_location=device))
    # pick a sample
    x_sample = torch.tensor(X[:1], dtype=torch.float32)
    Path('results').mkdir(exist_ok=True)
    ig = run_ig(model, x_sample, device)
    shap_vals = run_shap(model, x_sample, device)
    np.save('results/explanations_ig.npy', ig)
    if shap_vals is not None:
        np.save('results/explanations_shap.npy', shap_vals)
    print('Saved explanation outputs to results/')
if __name__ == '__main__':
    import argparse
    p = argparse.ArgumentParser()
    p.add_argument('--data', required=True)
    p.add_argument('--model', required=True)
    p.add_argument('--seq_len', type=int, default=60)
    args = p.parse_args()
    explain(args)
