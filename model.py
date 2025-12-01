"""PyTorch LSTM with simple self-attention layer."""
import torch
import torch.nn as nn

class SelfAttention(nn.Module):
    def __init__(self, hidden_dim):
        super().__init__()
        self.proj = nn.Linear(hidden_dim, 1)

    def forward(self, h):  # h: (batch, seq, hidden)
        scores = self.proj(h).squeeze(-1)  # (batch, seq)
        weights = torch.softmax(scores, dim=1).unsqueeze(-1)  # (batch, seq, 1)
        context = (h * weights).sum(dim=1)  # (batch, hidden)
        return context, weights

class LSTMWithAttention(nn.Module):
    def __init__(self, input_dim, hidden_dim=64, n_layers=1, dropout=0.1):
        super().__init__()
        self.lstm = nn.LSTM(input_dim, hidden_dim, n_layers, batch_first=True, dropout=dropout)
        self.attn = SelfAttention(hidden_dim)
        self.head = nn.Sequential(
            nn.Linear(hidden_dim, 32),
            nn.ReLU(),
            nn.Linear(32, 1)
        )

    def forward(self, x):
        # x: (batch, seq, features)
        out, _ = self.lstm(x)  # out: (batch, seq, hidden)
        context, weights = self.attn(out)
        y = self.head(context).squeeze(-1)
        return y, weights
