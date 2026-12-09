"""
Week 8: PyTorch RNN, LSTM, GRU & Bidirectional Sequence Classification
- Compares Vanilla RNN, LSTM, GRU, and BiLSTM on synthetic/offline sentiment sequences.
- Logs parameter counts, validation accuracy, and training runtime.
- Saves week08_sentiment_results.png and week08_output.txt.
"""

import time
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset


def make_sentiment_sequences(n_samples=1600, seq_len=24, vocab_size=80, seed=42):
    """
    Generates synthetic sentiment sequences where positive/negative signal words
    appear at different positions to test recurrent memory.
    """
    rng = np.random.default_rng(seed)
    pos_tokens = [2, 3, 4, 5]
    neg_tokens = [6, 7, 8, 9]

    X = rng.integers(10, vocab_size, size=(n_samples, seq_len))
    y = rng.integers(0, 2, size=n_samples)

    for i in range(n_samples):
        pos_idx = rng.integers(0, seq_len)
        if y[i] == 1:
            X[i, pos_idx] = rng.choice(pos_tokens)
        else:
            X[i, pos_idx] = rng.choice(neg_tokens)

    return torch.tensor(X, dtype=torch.long), torch.tensor(y, dtype=torch.long)


class SequenceClassifier(nn.Module):
    def __init__(self, vocab_size, cell_type="lstm", embed_dim=64, hidden_dim=64, bidirectional=False, num_classes=2):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, embed_dim, padding_idx=0)
        self.bidirectional = bidirectional
        cell_type = cell_type.lower()

        if cell_type == "rnn":
            self.rnn = nn.RNN(embed_dim, hidden_dim, batch_first=True, bidirectional=bidirectional)
        elif cell_type == "lstm":
            self.rnn = nn.LSTM(embed_dim, hidden_dim, batch_first=True, bidirectional=bidirectional)
        elif cell_type == "gru":
            self.rnn = nn.GRU(embed_dim, hidden_dim, batch_first=True, bidirectional=bidirectional)
        else:
            raise ValueError(f"Unsupported cell_type: {cell_type}")

        feat_dim = hidden_dim * (2 if bidirectional else 1)
        self.fc = nn.Linear(feat_dim, num_classes)

    def forward(self, x):
        emb = self.embedding(x)
        out, _ = self.rnn(emb)
        # Mean pool across sequence length
        pooled = out.mean(dim=1)
        return self.fc(pooled)


def train_and_eval_seq(model, train_loader, val_loader, epochs=8, lr=2e-3, device="cpu"):
    model.to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=lr)
    loss_fn = nn.CrossEntropyLoss()

    t0 = time.time()
    for _ in range(epochs):
        model.train()
        for bx, by in train_loader:
            bx, by = bx.to(device), by.to(device)
            opt.zero_grad()
            loss = loss_fn(model(bx), by)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            opt.step()
    elapsed = time.time() - t0

    model.eval()
    correct, total = 0, 0
    with torch.no_grad():
        for bx, by in val_loader:
            bx, by = bx.to(device), by.to(device)
            preds = model(bx).argmax(dim=1)
            correct += (preds == by).sum().item()
            total += by.size(0)

    acc = (correct / total) * 100.0
    params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    return acc, params, elapsed


def save_week8_plot(labels, accs, save_path="week08_sentiment_results.png"):
    fig, ax = plt.subplots(figsize=(8, 4.2))
    colors = ["#4e79a7", "#59a14f", "#f28e2b", "#e15759"]
    bars = ax.bar(labels, accs, color=colors[: len(labels)])
    ax.set_title("Week 8: Sequence Sentiment Classification Accuracy")
    ax.set_ylabel("Validation Accuracy (%)")
    ax.set_ylim(0, 100)
    ax.grid(axis="y", alpha=0.3)

    for bar, acc in zip(bars, accs):
        ax.text(bar.get_x() + bar.get_width() / 2, acc + 1.5, f"{acc:.1f}%", ha="center", va="bottom", fontsize=9)

    plt.tight_layout()
    plt.savefig(save_path, dpi=150)
    plt.close(fig)
    print(f"Saved Week 8 plot to {save_path}")


def run_week8(txt_save_path="week08_output.txt"):
    torch.manual_seed(42)
    device = "cuda" if torch.cuda.is_available() else "cpu"

    vocab_size = 80
    X, y = make_sentiment_sequences(n_samples=1600, seq_len=24, vocab_size=vocab_size, seed=42)
    split = int(0.8 * len(X))
    train_loader = DataLoader(TensorDataset(X[:split], y[:split]), batch_size=64, shuffle=True)
    val_loader = DataLoader(TensorDataset(X[split:], y[split:]), batch_size=128)

    configs = [
        ("Vanilla RNN", "rnn", False),
        ("LSTM", "lstm", False),
        ("GRU", "gru", False),
        ("BiLSTM", "lstm", True),
    ]

    labels, accs = [], []
    lines = ["Week 8: RNN / LSTM / GRU / BiLSTM Sentiment Results", "=" * 68]

    for label, cell, bidir in configs:
        model = SequenceClassifier(vocab_size=vocab_size, cell_type=cell, bidirectional=bidir)
        acc, params, elapsed = train_and_eval_seq(model, train_loader, val_loader, epochs=8, lr=2e-3, device=device)
        labels.append(label)
        accs.append(acc)
        line = f"{label:14s} | Val Acc: {acc:5.2f}% | Params: {params:7d} | Time: {elapsed:.2f}s"
        print(line)
        lines.append(line)

    save_week8_plot(labels, accs)

    with open(txt_save_path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")
    print(f"Saved Week 8 text output to {txt_save_path}")


if __name__ == "__main__":
    run_week8()