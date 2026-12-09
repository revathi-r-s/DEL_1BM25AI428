"""
Week 10: Transformer Encoder from Scratch + Spoken Digits Classification & Attention Map
- Compares CNN-BiGRU Baseline, Compact Transformer (Standard), and Transformer + ConvFFN Extension.
- Logs accuracy, Macro-F1, parameter count, runtime, and GPU memory.
- Saves week10_attention_map.png, week10_model_comparison.png, and week10_output.txt.
"""

import math
import time
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, TensorDataset


def make_spoken_digits_features(n_samples=1200, seq_len=25, feat_dim=32, num_classes=10, seed=42):
    """
    Generates synthetic time-frequency spectral sequences representing spoken digits 0-9.
    Each digit class has a distinct formant/time-step activation signature plus noise.
    """
    rng = np.random.default_rng(seed)
    X = rng.normal(0.0, 0.35, size=(n_samples, seq_len, feat_dim)).astype(np.float32)
    y = rng.integers(0, num_classes, size=n_samples)

    for i in range(n_samples):
        digit = int(y[i])
        freq_center = (digit * 3) % feat_dim
        time_center = (digit * 2 + 4) % seq_len
        t_idx = np.arange(seq_len)[:, None]
        f_idx = np.arange(feat_dim)[None, :]
        pattern = 3.5 * np.exp(-0.5 * (((t_idx - time_center) / 2.2) ** 2 + ((f_idx - freq_center) / 2.5) ** 2))
        X[i] += pattern.astype(np.float32)

    return torch.tensor(X, dtype=torch.float32), torch.tensor(y, dtype=torch.long)


def macro_f1_score(y_true, y_pred, num_classes=10):
    f1s = []
    for c in range(num_classes):
        tp = ((y_pred == c) & (y_true == c)).sum().item()
        fp = ((y_pred == c) & (y_true != c)).sum().item()
        fn = ((y_pred != c) & (y_true == c)).sum().item()
        denom = 2 * tp + fp + fn
        f1s.append((2 * tp / denom) if denom > 0 else 0.0)
    return float(np.mean(f1s))


class CNNBiGRUBaseline(nn.Module):
    def __init__(self, feat_dim=32, d_model=64, num_classes=10):
        super().__init__()
        self.conv = nn.Conv1d(feat_dim, d_model, kernel_size=3, padding=1)
        self.gru = nn.GRU(d_model, d_model // 2, batch_first=True, bidirectional=True)
        self.fc = nn.Linear(d_model, num_classes)

    def forward(self, x):
        h = F.relu(self.conv(x.transpose(1, 2))).transpose(1, 2)
        out, _ = self.gru(h)
        return self.fc(out.mean(dim=1)), None


class MultiHeadSelfAttention(nn.Module):
    def __init__(self, d_model, num_heads):
        super().__init__()
        assert d_model % num_heads == 0
        self.d_model = d_model
        self.num_heads = num_heads
        self.d_head = d_model // num_heads
        self.qkv = nn.Linear(d_model, d_model * 3)
        self.proj = nn.Linear(d_model, d_model)

    def forward(self, x):
        B, T, D = x.shape
        qkv = self.qkv(x).view(B, T, 3, self.num_heads, self.d_head).permute(2, 0, 3, 1, 4)
        q, k, v = qkv[0], qkv[1], qkv[2]
        scores = (q @ k.transpose(-2, -1)) / math.sqrt(self.d_head)
        attn_weights = F.softmax(scores, dim=-1)
        out = (attn_weights @ v).transpose(1, 2).contiguous().view(B, T, D)
        return self.proj(out), attn_weights


class TransformerEncoderBlock(nn.Module):
    def __init__(self, d_model=64, num_heads=4, mlp_ratio=2, use_conv_ffn=False, dropout=0.1):
        super().__init__()
        self.norm1 = nn.LayerNorm(d_model)
        self.attn = MultiHeadSelfAttention(d_model, num_heads)
        self.drop1 = nn.Dropout(dropout)
        self.norm2 = nn.LayerNorm(d_model)
        self.use_conv_ffn = use_conv_ffn

        if use_conv_ffn:
            self.ffn = nn.Sequential(
                nn.Conv1d(d_model, d_model * mlp_ratio, kernel_size=3, padding=1),
                nn.GELU(),
                nn.Dropout(dropout),
                nn.Conv1d(d_model * mlp_ratio, d_model, kernel_size=1),
            )
        else:
            self.ffn = nn.Sequential(
                nn.Linear(d_model, d_model * mlp_ratio),
                nn.GELU(),
                nn.Dropout(dropout),
                nn.Linear(d_model * mlp_ratio, d_model),
            )
        self.drop2 = nn.Dropout(dropout)

    def forward(self, x):
        norm_x = self.norm1(x)
        attn_out, attn_weights = self.attn(norm_x)
        x = x + self.drop1(attn_out)

        h = self.norm2(x)
        if self.use_conv_ffn:
            ffn_out = self.ffn(h.transpose(1, 2)).transpose(1, 2)
        else:
            ffn_out = self.ffn(h)
        x = x + self.drop2(ffn_out)
        return x, attn_weights


class CompactTransformerClassifier(nn.Module):
    def __init__(self, feat_dim=32, seq_len=25, d_model=64, num_heads=4, num_layers=2, use_conv_ffn=False, num_classes=10):
        super().__init__()
        self.cls_token = nn.Parameter(torch.zeros(1, 1, d_model))
        self.pos_embed = nn.Parameter(torch.zeros(1, seq_len + 1, d_model))
        self.in_proj = nn.Linear(feat_dim, d_model)
        self.layers = nn.ModuleList([
            TransformerEncoderBlock(d_model=d_model, num_heads=num_heads, use_conv_ffn=use_conv_ffn)
            for _ in range(num_layers)
        ])
        self.norm = nn.LayerNorm(d_model)
        self.head = nn.Linear(d_model, num_classes)
        nn.init.normal_(self.cls_token, std=0.02)
        nn.init.normal_(self.pos_embed, std=0.02)

    def forward(self, x):
        B = x.size(0)
        h = self.in_proj(x)
        cls_tokens = self.cls_token.expand(B, -1, -1)
        h = torch.cat([cls_tokens, h], dim=1) + self.pos_embed

        last_attn = None
        for layer in self.layers:
            h, last_attn = layer(h)

        h = self.norm(h)
        logits = self.head(h[:, 0, :])
        return logits, last_attn


def save_attention_map(attn_weights, save_path="week10_attention_map.png"):
    # attn_weights: (B, num_heads, T, T) -> plot sample 0, head 0
    mat = attn_weights[0, 0].detach().cpu().numpy()
    fig, ax = plt.subplots(figsize=(6.2, 5.2))
    im = ax.imshow(mat, cmap="viridis", aspect="auto")
    ax.set_title("Transformer Encoder Layer 1, Head 1 Attention")
    ax.set_xlabel("Key Token Position (0 = [CLS])")
    ax.set_ylabel("Query Token Position (0 = [CLS])")
    plt.colorbar(im, ax=ax, label="Attention Weight")
    plt.tight_layout()
    plt.savefig(save_path, dpi=150)
    plt.close(fig)
    print(f"Saved attention heatmap to {save_path}")


def save_week10_comparison_plot(labels, accs, save_path="week10_model_comparison.png"):
    fig, ax = plt.subplots(figsize=(8.2, 4.2))
    colors = ["#4e79a7", "#59a14f", "#e15759"]
    bars = ax.bar(labels, accs, color=colors[: len(labels)])
    ax.set_title("Week 10: Spoken Digits Classification Accuracy")
    ax.set_ylabel("Validation Accuracy (%)")
    ax.set_ylim(0, 110)
    ax.grid(axis="y", alpha=0.3)

    for bar, acc in zip(bars, accs):
        ax.text(bar.get_x() + bar.get_width() / 2, acc + 1.5, f"{acc:.1f}%", ha="center", va="bottom", fontsize=9)

    plt.tight_layout()
    plt.savefig(save_path, dpi=150)
    plt.close(fig)
    print(f"Saved Week 10 comparison chart to {save_path}")


def run_week10(txt_save_path="week10_output.txt"):
    torch.manual_seed(42)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats(device)

    X, y = make_spoken_digits_features(n_samples=1200, seq_len=25, feat_dim=32, num_classes=10, seed=42)
    split = int(0.8 * len(X))
    train_loader = DataLoader(TensorDataset(X[:split], y[:split]), batch_size=64, shuffle=True)
    val_loader = DataLoader(TensorDataset(X[split:], y[split:]), batch_size=128)

    models = [
        ("CNN-BiGRU Baseline", "CNN-BiGRU", CNNBiGRUBaseline()),
        ("Compact Transformer (Standard)", "Compact Transformer", CompactTransformerClassifier(use_conv_ffn=False)),
        ("Transformer + ConvFFN Extension", "Transformer + ConvFFN", CompactTransformerClassifier(use_conv_ffn=True)),
    ]

    short_labels, accs = [], []
    lines = ["Week 10: Spoken Digits Transformer & Baseline Results", "=" * 88]
    sample_attn = None

    for full_name, short_name, model in models:
        model.to(device)
        opt = torch.optim.AdamW(model.parameters(), lr=2e-3, weight_decay=1e-4)

        t0 = time.time()
        for _ in range(12):
            model.train()
            for bx, by in train_loader:
                bx, by = bx.to(device), by.to(device)
                opt.zero_grad()
                logits, _ = model(bx)
                F.cross_entropy(logits, by).backward()
                opt.step()
        elapsed = time.time() - t0

        model.eval()
        all_preds, all_targets = [], []
        with torch.no_grad():
            for bx, by in val_loader:
                bx, by = bx.to(device), by.to(device)
                logits, attn = model(bx)
                if attn is not None and sample_attn is None:
                    sample_attn = attn
                all_preds.append(logits.argmax(dim=1).cpu())
                all_targets.append(by.cpu())

        y_pred = torch.cat(all_preds)
        y_true = torch.cat(all_targets)
        acc = (y_pred == y_true).float().mean().item() * 100.0
        mf1 = macro_f1_score(y_true, y_pred, num_classes=10)
        params = sum(p.numel() for p in model.parameters() if p.requires_grad)
        gpu_mem_mb = (torch.cuda.max_memory_allocated(device) / (1024 ** 2)) if torch.cuda.is_available() else 0.0

        short_labels.append(short_name)
        accs.append(acc)
        line = (
            f"{full_name:33s} | Acc: {acc:6.2f}% | Macro-F1: {mf1:.3f} | "
            f"Params: {params:7d} | Time: {elapsed:.2f}s | GPU Mem: {gpu_mem_mb:.1f} MB"
        )
        print(line)
        lines.append(line)

    if sample_attn is not None:
        save_attention_map(sample_attn)
    save_week10_comparison_plot(short_labels, accs)

    with open(txt_save_path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")
    print(f"Saved Week 10 text output to {txt_save_path}")


if __name__ == "__main__":
    run_week10()