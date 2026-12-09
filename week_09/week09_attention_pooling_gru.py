"""
Week 9: Attention Pooling & Gated Sequence Models (BiGRU)
- Compares BiGRU + Mean Pooling, BiGRU + Learned Attention Pooling, and Conv-BiGRU + Gated Attention.
- Tracks validation accuracy, parameter count, and runtime.
- Saves week09_attention_results.png and week09_output.txt.
"""

import time
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, TensorDataset


def make_sequence_classification_data(n_samples=1600, seq_len=24, vocab_size=80, num_classes=4, seed=42):
    """
    Generates synthetic sequence data where salient signal tokens at key positions
    determine the class label, rewarding selective attention over uniform pooling.
    """
    rng = np.random.default_rng(seed)
    X = rng.integers(num_classes + 2, vocab_size, size=(n_samples, seq_len))
    y = rng.integers(0, num_classes, size=n_samples)

    for i in range(n_samples):
        signal_pos = int(rng.integers(0, seq_len))
        # Token 2 + class label acts as the class-specific cue
        X[i, signal_pos] = 2 + int(y[i])

    return torch.tensor(X, dtype=torch.long), torch.tensor(y, dtype=torch.long)


class AttentionPool(nn.Module):
    def __init__(self, hidden_dim):
        super().__init__()
        self.attn = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.Tanh(),
            nn.Linear(hidden_dim // 2, 1),
        )

    def forward(self, h):
        # h: (B, T, H)
        scores = self.attn(h).squeeze(-1)  # (B, T)
        weights = F.softmax(scores, dim=-1).unsqueeze(-1)  # (B, T, 1)
        return (h * weights).sum(dim=1)  # (B, H)


class GatedAttentionPool(nn.Module):
    def __init__(self, hidden_dim):
        super().__init__()
        self.proj_v = nn.Linear(hidden_dim, hidden_dim)
        self.proj_g = nn.Linear(hidden_dim, hidden_dim)
        self.score = nn.Linear(hidden_dim, 1)

    def forward(self, h):
        # h: (B, T, H)
        gated = self.proj_v(h) * torch.sigmoid(self.proj_g(h))
        weights = F.softmax(self.score(gated).squeeze(-1), dim=-1).unsqueeze(-1)
        return (h * weights).sum(dim=1)


class SequenceAttentionClassifier(nn.Module):
    def __init__(self, vocab_size, pool_mode="attn", use_conv=False, embed_dim=64, hidden_dim=64, num_classes=4):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, embed_dim, padding_idx=0)
        self.use_conv = use_conv
        if use_conv:
            self.conv = nn.Conv1d(embed_dim, embed_dim, kernel_size=3, padding=1)

        self.gru = nn.GRU(embed_dim, hidden_dim, batch_first=True, bidirectional=True)
        feat_dim = hidden_dim * 2
        self.pool_mode = pool_mode

        if pool_mode == "attn":
            self.pool = AttentionPool(feat_dim)
        elif pool_mode == "gated_attn":
            self.pool = GatedAttentionPool(feat_dim)
        elif pool_mode == "mean":
            self.pool = None
        else:
            raise ValueError(f"Unknown pool_mode: {pool_mode}")

        self.fc = nn.Linear(feat_dim, num_classes)

    def forward(self, x):
        emb = self.embedding(x)
        if self.use_conv:
            emb = F.relu(self.conv(emb.transpose(1, 2))).transpose(1, 2)
        h, _ = self.gru(emb)
        if self.pool is None:
            pooled = h.mean(dim=1)
        else:
            pooled = self.pool(h)
        return self.fc(pooled)


def train_and_eval(model, train_loader, val_loader, epochs=10, lr=2e-3, device="cpu"):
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
            correct += (model(bx).argmax(dim=1) == by).sum().item()
            total += by.size(0)

    acc = (correct / total) * 100.0
    params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    return acc, params, elapsed


def save_week9_plot(labels, accs, save_path="week09_attention_results.png"):
    fig, ax = plt.subplots(figsize=(8.2, 4.3))
    colors = ["#4e79a7", "#59a14f", "#f28e2b"]
    bars = ax.bar(labels, accs, color=colors[: len(labels)])
    ax.set_title("Week 9: Attention Pooling & Gated Sequence Models")
    ax.set_ylabel("Validation Accuracy (%)")
    ax.set_ylim(0, 100)
    ax.grid(axis="y", alpha=0.3)

    for bar, acc in zip(bars, accs):
        ax.text(bar.get_x() + bar.get_width() / 2, acc + 1.5, f"{acc:.1f}%", ha="center", va="bottom", fontsize=9)

    plt.tight_layout()
    plt.savefig(save_path, dpi=150)
    plt.close(fig)
    print(f"Saved Week 9 plot to {save_path}")


def run_week9(txt_save_path="week09_output.txt"):
    torch.manual_seed(42)
    device = "cuda" if torch.cuda.is_available() else "cpu"

    vocab_size = 80
    X, y = make_sequence_classification_data(n_samples=1600, seq_len=24, vocab_size=vocab_size, num_classes=4, seed=42)
    split = int(0.8 * len(X))
    train_loader = DataLoader(TensorDataset(X[:split], y[:split]), batch_size=64, shuffle=True)
    val_loader = DataLoader(TensorDataset(X[split:], y[split:]), batch_size=128)

    configs = [
        ("BiGRU + Mean Pool", "mean", False),
        ("BiGRU + Learned Attention Pool", "attn", False),
        ("Extension: Conv-BiGRU + Gated Attn", "gated_attn", True),
    ]

    short_labels = ["BiGRU + Mean Pool", "BiGRU + Attn Pool", "Conv-BiGRU + Gated Attn"]
    accs = []
    lines = ["Week 9: Attention Pooling & Gated Sequence Models Results", "=" * 72]

    for full_name, pool_mode, use_conv in configs:
        model = SequenceAttentionClassifier(vocab_size=vocab_size, pool_mode=pool_mode, use_conv=use_conv)
        acc, params, elapsed = train_and_eval(model, train_loader, val_loader, epochs=10, lr=2e-3, device=device)
        accs.append(acc)
        line = f"{full_name:35s} | Val Accuracy: {acc:5.2f}% | Params: {params:6d} | Time: {elapsed:.2f}s"
        print(line)
        lines.append(line)

    save_week9_plot(short_labels, accs)

    with open(txt_save_path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")
    print(f"Saved Week 9 text output to {txt_save_path}")


if __name__ == "__main__":
    run_week9()