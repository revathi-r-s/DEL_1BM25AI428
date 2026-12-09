"""
Week 3: Optimization, Learning-Rate Scheduling, and Regularization
1. Batch, Stochastic (SGD), and Mini-Batch Gradient Descent on a small synthetic dataset.
2. Momentum & Adaptive Optimizers (SGD+Momentum, AdamW) with Constant vs. Cosine LR schedules.
3. Regularization comparison on Fashion-MNIST subset: Dropout, L2 Weight Decay, Early Stopping.
4. Plain MLP vs. Residual MLP under controlled training conditions.
5. Saves summary plot to week03_results.png.
"""

import copy
import matplotlib.pyplot as plt
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Subset, TensorDataset
from torchvision import datasets, transforms


def demo_gd_variants():
    torch.manual_seed(42)
    X = torch.randn(200, 10)
    true_w = torch.randn(10, 1)
    y = X @ true_w + 0.1 * torch.randn(200, 1)

    for mode, bs in [("Batch GD", 200), ("Mini-Batch GD (32)", 32), ("Stochastic GD (1)", 1)]:
        model = nn.Linear(10, 1)
        opt = torch.optim.SGD(model.parameters(), lr=0.02)
        loader = DataLoader(TensorDataset(X, y), batch_size=bs, shuffle=True)
        for _ in range(15):
            for bx, by in loader:
                opt.zero_grad()
                loss = nn.functional.mse_loss(model(bx), by)
                loss.backward()
                opt.step()
        final_loss = nn.functional.mse_loss(model(X), y).item()
        print(f"{mode:22s} | Final MSE: {final_loss:.5f}")


class PlainMLP(nn.Module):
    def __init__(self, in_dim=784, hidden=256, num_classes=10, dropout=0.0):
        super().__init__()
        self.net = nn.Sequential(
            nn.Flatten(),
            nn.Linear(in_dim, hidden),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden, hidden),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden, hidden),
            nn.ReLU(),
            nn.Linear(hidden, num_classes),
        )

    def forward(self, x):
        return self.net(x)


class ResidualMLPBlock(nn.Module):
    def __init__(self, dim, dropout=0.0):
        super().__init__()
        self.block = nn.Sequential(
            nn.Linear(dim, dim),
            nn.LayerNorm(dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(dim, dim),
            nn.LayerNorm(dim),
        )
        self.act = nn.ReLU()

    def forward(self, x):
        return self.act(x + self.block(x))


class ResidualMLP(nn.Module):
    def __init__(self, in_dim=784, hidden=256, num_classes=10, dropout=0.0):
        super().__init__()
        self.in_proj = nn.Sequential(nn.Flatten(), nn.Linear(in_dim, hidden), nn.ReLU())
        self.res1 = ResidualMLPBlock(hidden, dropout)
        self.res2 = ResidualMLPBlock(hidden, dropout)
        self.head = nn.Linear(hidden, num_classes)

    def forward(self, x):
        h = self.in_proj(x)
        h = self.res1(h)
        h = self.res2(h)
        return self.head(h)


def get_fashion_subset(n_train=3000, n_val=1000, augment=False):
    train_tfms = [transforms.ToTensor()]
    if augment:
        train_tfms = [
            transforms.RandomHorizontalFlip(),
            transforms.RandomAffine(degrees=10, translate=(0.05, 0.05)),
            transforms.ToTensor(),
        ]
    train_ds = datasets.FashionMNIST("./data", train=True, download=True, transform=transforms.Compose(train_tfms))
    val_ds = datasets.FashionMNIST("./data", train=False, download=True, transform=transforms.ToTensor())
    return Subset(train_ds, range(n_train)), Subset(val_ds, range(n_val))


def train_and_eval(model, train_loader, val_loader, optimizer, scheduler=None, epochs=15, patience=4, device="cpu"):
    model.to(device)
    criterion = nn.CrossEntropyLoss()
    best_val_loss = float("inf")
    best_weights = copy.deepcopy(model.state_dict())
    wait = 0
    val_losses = []

    for _ in range(epochs):
        model.train()
        for bx, by in train_loader:
            bx, by = bx.to(device), by.to(device)
            optimizer.zero_grad()
            loss = criterion(model(bx), by)
            loss.backward()
            optimizer.step()
        if scheduler is not None:
            scheduler.step()

        model.eval()
        val_loss, correct, total = 0.0, 0, 0
        with torch.no_grad():
            for bx, by in val_loader:
                bx, by = bx.to(device), by.to(device)
                logits = model(bx)
                val_loss += criterion(logits, by).item() * by.size(0)
                correct += (logits.argmax(1) == by).sum().item()
                total += by.size(0)
        val_loss /= total
        val_losses.append(val_loss)
        if val_loss < best_val_loss:
            best_val_loss = val_loss
            best_weights = copy.deepcopy(model.state_dict())
            wait = 0
        else:
            wait += 1
            if wait >= patience:
                break

    model.load_state_dict(best_weights)
    model.eval()
    correct, total = 0, 0
    with torch.no_grad():
        for bx, by in val_loader:
            bx, by = bx.to(device), by.to(device)
            correct += (model(bx).argmax(1) == by).sum().item()
            total += by.size(0)
    return correct / total, val_losses


if __name__ == "__main__":
    device = "cuda" if torch.cuda.is_available() else "cpu"
    demo_gd_variants()

    train_sub, val_sub = get_fashion_subset(augment=False)
    train_loader = DataLoader(train_sub, batch_size=64, shuffle=True)
    val_loader = DataLoader(val_sub, batch_size=128)

    configs = [
        ("Plain + SGD Momentum (Const LR)", PlainMLP(), lambda p: torch.optim.SGD(p, lr=0.05, momentum=0.9), None),
        ("Plain + AdamW + CosineLR", PlainMLP(), lambda p: torch.optim.AdamW(p, lr=1e-3, weight_decay=1e-4), "cosine"),
        ("Plain + Dropout(0.3) + L2", PlainMLP(dropout=0.3), lambda p: torch.optim.AdamW(p, lr=1e-3, weight_decay=1e-2), "cosine"),
        ("ResidualMLP + Dropout(0.2)", ResidualMLP(dropout=0.2), lambda p: torch.optim.AdamW(p, lr=1e-3, weight_decay=1e-3), "cosine"),
    ]

    results = {}
    loss_curves = {}
    for name, model, opt_fn, sched_type in configs:
        opt = opt_fn(model.parameters())
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=15) if sched_type == "cosine" else None
        acc, val_losses = train_and_eval(model, train_loader, val_loader, opt, sched, epochs=15, device=device)
        results[name] = acc * 100
        loss_curves[name] = val_losses
        print(f"{name:35s} | Best Val Acc: {acc * 100:.2f}%")

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4.8))
    for name, losses in loss_curves.items():
        ax1.plot(range(1, len(losses) + 1), losses, marker="o", markersize=3, label=name)
    ax1.set_title("Week 3: Validation Loss by Epoch")
    ax1.set_xlabel("Epoch")
    ax1.set_ylabel("Cross-Entropy Loss")
    ax1.legend(fontsize=8)
    ax1.grid(True, alpha=0.3)

    short_names = ["SGD Mom", "AdamW+Cos", "Drop+L2", "ResMLP"]
    accs_list = [results[k] for k, *_ in configs]
    ax2.bar(short_names, accs_list, color=["#4e79a7", "#59a14f", "#f28e2b", "#e15759"])
    ax2.set_title("Week 3: Best Validation Accuracy")
    ax2.set_ylabel("Validation Accuracy (%)")
    ax2.set_ylim(0, 100)
    ax2.grid(axis="y", alpha=0.3)

    plt.tight_layout()
    plt.savefig("week03_results.png", dpi=150)
    plt.close(fig)
    print("Saved Week 3 plot to week03_results.png")