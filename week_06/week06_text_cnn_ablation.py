"""
Week 6: Multi-Kernel 1D CNN for AG News Text Classification + Student Extension & Ablation
- Baseline 1: Mean-Pooled Word Embedding Classifier
- Baseline 2: Multi-Kernel 1D CNN (kernel sizes 2, 3, 4)
- Student Extension: Gated Convolution (GLU-style 1D Conv) + Character-Ngram Hash Fusion + Spelling Noise Eval
- Ablation study comparing each component + saves week06_ablation_results.png.
"""

from collections import Counter
import csv
import os
import random
import re
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, TensorDataset


def tokenize(text):
    return re.findall(r"[a-z0-9]+", text.lower())


def inject_typos(text, prob=0.15):
    words = text.split()
    out = []
    for w in words:
        if len(w) > 3 and random.random() < prob:
            idx = random.randint(1, len(w) - 2)
            w = w[:idx] + w[idx + 1] + w[idx] + w[idx + 2 :]
        out.append(w)
    return " ".join(out)


def char_hash_features(text, num_buckets=512):
    vec = torch.zeros(num_buckets)
    clean = f"<{text.lower()}>"
    for i in range(len(clean) - 2):
        trigram = clean[i : i + 3]
        vec[hash(trigram) % num_buckets] += 1.0
    return vec / (vec.norm() + 1e-8)


class MeanPoolBaseline(nn.Module):
    def __init__(self, vocab_size, embed_dim=128, num_classes=4):
        super().__init__()
        self.emb = nn.Embedding(vocab_size, embed_dim, padding_idx=0)
        self.fc = nn.Linear(embed_dim, num_classes)

    def forward(self, x, char_feats=None):
        mask = (x != 0).unsqueeze(-1).float()
        pooled = (self.emb(x) * mask).sum(1) / mask.sum(1).clamp(min=1.0)
        return self.fc(pooled)


class MultiKernelTextCNN(nn.Module):
    def __init__(
        self,
        vocab_size,
        embed_dim=128,
        num_filters=64,
        kernels=(2, 3, 4),
        num_classes=4,
        use_gating=False,
        char_dim=0,
        dropout=0.3,
    ):
        super().__init__()
        self.use_gating = use_gating
        self.char_dim = char_dim
        self.emb = nn.Embedding(vocab_size, embed_dim, padding_idx=0)
        out_ch = num_filters * 2 if use_gating else num_filters
        self.convs = nn.ModuleList([nn.Conv1d(embed_dim, out_ch, k, padding=k // 2) for k in kernels])
        total_dim = num_filters * len(kernels) + char_dim
        self.drop = nn.Dropout(dropout)
        self.fc = nn.Linear(total_dim, num_classes)

    def forward(self, x, char_feats=None):
        e = self.emb(x).transpose(1, 2)  # (B, E, T)
        pooled_maps = []
        for conv in self.convs:
            c = conv(e)
            if self.use_gating:
                a, b = c.chunk(2, dim=1)
                c = a * torch.sigmoid(b)
            else:
                c = F.relu(c)
            pooled_maps.append(F.adaptive_max_pool1d(c, 1).squeeze(-1))
        feat = torch.cat(pooled_maps, dim=1)
        if self.char_dim > 0 and char_feats is not None:
            feat = torch.cat([feat, char_feats], dim=1)
        return self.fc(self.drop(feat))


def resolve_ag_news_csv():
    candidates = [
        "datasets/ag_news_subset.csv",
        "../datasets/ag_news_subset.csv",
        "/Users/revathiharsha/Downloads/DL_Lab_VSCode_Full/datasets/ag_news_subset.csv",
    ]
    if "__file__" in globals():
        here = os.path.dirname(os.path.abspath(__file__))
        candidates.extend([
            os.path.join(here, "../datasets/ag_news_subset.csv"),
            os.path.join(here, "datasets/ag_news_subset.csv"),
        ])
    return next((p for p in candidates if os.path.exists(p)), None)


def load_ag_news_subset(n_train=6000, n_test=1500, max_len=60, max_vocab=15000):
    try:
        from datasets import load_dataset

        ds = load_dataset("ag_news")
        train_texts = [ds["train"][i]["text"] for i in range(min(n_train, len(ds["train"])))]
        train_labels = [ds["train"][i]["label"] for i in range(min(n_train, len(ds["train"])))]
        test_texts = [ds["test"][i]["text"] for i in range(min(n_test, len(ds["test"])))]
        test_labels = [ds["test"][i]["label"] for i in range(min(n_test, len(ds["test"])))]
        print(f"Loaded AG News from Hugging Face ({len(train_texts)} train, {len(test_texts)} test)")
    except Exception:
        csv_path = resolve_ag_news_csv()
        if csv_path is None:
            raise FileNotFoundError("Could not load 'ag_news' via Hugging Face or find ag_news_subset.csv.")

        texts, labels = [], []
        with open(csv_path, "r", encoding="utf-8", errors="replace") as f:
            reader = csv.DictReader(f)
            for row in reader:
                text_val = row.get("text") or row.get("description") or ""
                label_val = row.get("label") if row.get("label") is not None else row.get("class_index", 0)
                if text_val.strip():
                    texts.append(text_val)
                    labels.append(int(float(label_val)))

        split_idx = max(1, int(0.8 * len(texts)))
        train_texts = texts[:split_idx][:n_train]
        train_labels = labels[:split_idx][:n_train]
        test_texts = texts[split_idx:][:n_test]
        test_labels = labels[split_idx:][:n_test]
        print(f"Loaded offline AG News subset from {csv_path} ({len(train_texts)} train, {len(test_texts)} test)")

    counter = Counter(tok for t in train_texts for tok in tokenize(t))
    vocab = {"<pad>": 0, "<unk>": 1}
    for word, _ in counter.most_common(max_vocab - 2):
        vocab[word] = len(vocab)

    def encode(texts):
        ids = torch.zeros((len(texts), max_len), dtype=torch.long)
        chars = torch.stack([char_hash_features(t) for t in texts])
        for i, t in enumerate(texts):
            toks = [vocab.get(w, 1) for w in tokenize(t)[:max_len]]
            ids[i, : len(toks)] = torch.tensor(toks)
        return ids, chars

    tr_x, tr_c = encode(train_texts)
    te_x, te_c = encode(test_texts)
    noisy_x, noisy_c = encode([inject_typos(t, prob=0.25) for t in test_texts])

    return (
        TensorDataset(tr_x, tr_c, torch.tensor(train_labels)),
        TensorDataset(te_x, te_c, torch.tensor(test_labels)),
        TensorDataset(noisy_x, noisy_c, torch.tensor(test_labels)),
        len(vocab),
    )


def evaluate(model, loader, device):
    model.eval()
    correct, total = 0, 0
    with torch.no_grad():
        for bx, bc, by in loader:
            bx, bc, by = bx.to(device), bc.to(device), by.to(device)
            correct += (model(bx, bc).argmax(1) == by).sum().item()
            total += by.size(0)
    return correct / total


def save_week6_plot(short_labels, clean_accs, noisy_accs, save_path="week06_ablation_results.png"):
    x = np.arange(len(short_labels))
    width = 0.36

    fig, ax = plt.subplots(figsize=(9, 4.5))
    ax.bar(x - width / 2, clean_accs, width, label="Clean Text Acc (%)", color="#4e79a7")
    ax.bar(x + width / 2, noisy_accs, width, label="Typo-Noisy Acc (%)", color="#f28e2b")
    ax.set_title("Week 6: AG News Text CNN Ablation (Clean vs. Spelling Noise)")
    ax.set_ylabel("Accuracy (%)")
    ax.set_xticks(x)
    ax.set_xticklabels(short_labels, rotation=15, ha="right")
    ax.set_ylim(0, 100)
    ax.legend()
    ax.grid(axis="y", alpha=0.3)

    plt.tight_layout()
    plt.savefig(save_path, dpi=150)
    plt.close(fig)
    print(f"Saved Week 6 ablation plot to {save_path}")


def run_ablation():
    random.seed(42)
    np.random.seed(42)
    torch.manual_seed(42)

    device = "cuda" if torch.cuda.is_available() else "cpu"
    train_ds, clean_ds, noisy_ds, vocab_size = load_ag_news_subset()
    train_loader = DataLoader(train_ds, batch_size=64, shuffle=True)
    clean_loader = DataLoader(clean_ds, batch_size=128)
    noisy_loader = DataLoader(noisy_ds, batch_size=128)

    variants = [
        ("1. Mean-Pooled Embedding Baseline", "Mean Pool", MeanPoolBaseline(vocab_size)),
        ("2. Multi-Kernel 1D CNN (Standard)", "Multi-Kernel CNN", MultiKernelTextCNN(vocab_size, use_gating=False, char_dim=0)),
        ("3. + Gated Convolution (Ablation)", "+ Gated Conv", MultiKernelTextCNN(vocab_size, use_gating=True, char_dim=0)),
        ("4. + Gated Conv + Char Fusion", "+ Char Fusion", MultiKernelTextCNN(vocab_size, use_gating=True, char_dim=512)),
    ]

    short_labels, clean_scores, noisy_scores = [], [], []
    for full_name, short_name, model in variants:
        model.to(device)
        opt = torch.optim.AdamW(model.parameters(), lr=2e-3)
        for _ in range(5):
            model.train()
            for bx, bc, by in train_loader:
                bx, bc, by = bx.to(device), bc.to(device), by.to(device)
                opt.zero_grad()
                F.cross_entropy(model(bx, bc), by).backward()
                opt.step()
        clean_acc = evaluate(model, clean_loader, device) * 100
        noisy_acc = evaluate(model, noisy_loader, device) * 100
        short_labels.append(short_name)
        clean_scores.append(clean_acc)
        noisy_scores.append(noisy_acc)
        print(f"{full_name:36s} | Clean Acc: {clean_acc:5.2f}% | Typo-Noisy Acc: {noisy_acc:5.2f}%")

    save_week6_plot(short_labels, clean_scores, noisy_scores)


if __name__ == "__main__":
    run_ablation()