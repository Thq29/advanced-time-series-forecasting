"""Generate synthetic multivariate time series data with trend, seasonality, and noise."""
import numpy as np
import pandas as pd
import argparse
from pathlib import Path

def make_series(n_samples=2000, seq_len=60, n_features=3, seed=42):
    rng = np.random.RandomState(seed)
    t = np.arange(n_samples)
    data = []
    for f in range(n_features):
        trend = 0.001 * (f+1) * t
        season = 0.5 * np.sin(2 * np.pi * t / (50 + 10*f))
        noise = 0.2 * rng.randn(n_samples)
        exog = 0.1 * rng.randn(n_samples)  # extra noise feature
        series = trend + season + noise + 0.05 * exog
        data.append(series)
    df = pd.DataFrame(np.array(data).T, columns=[f'feat_{i}' for i in range(n_features)])
    # target: next-step of first feature (one-step forecasting example)
    df['target'] = df['feat_0'].shift(-1).fillna(method='ffill')
    return df

if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--n_samples', type=int, default=2000)
    p.add_argument('--seq_len', type=int, default=60)
    p.add_argument('--n_features', type=int, default=3)
    p.add_argument('--out', type=str, default='data/synthetic.csv')
    args = p.parse_args()
    Path('data').mkdir(parents=True, exist_ok=True)
    df = make_series(args.n_samples, args.seq_len, args.n_features)
    df.to_csv(args.out, index=False)
    print('Saved', args.out)
