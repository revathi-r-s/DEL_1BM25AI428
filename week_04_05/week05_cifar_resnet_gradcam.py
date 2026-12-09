"""
Weeks 4-5 (Part 2): CIFAR-10 CNNs, Residual Connections, Pretrained Fine-Tuning & Grad-CAM
- Plain CNN vs. Residual CNN with BatchNorm and Data Augmentation.
- Pretrained lightweight CNN (MobileNetV2): Frozen feature extraction vs. partial fine-tuning.
- Feature map visualization and Grad-CAM explanation generator.
- Saves week05_gradcam_sample.png and week05_cifar_results.png.
"""

import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Subset
from torchvision import datasets, models, transforms


class PlainCNN(nn.Module):
    def __init__(self, num_classes=10):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(3, 32, 3, padding=1), nn.BatchNorm2d(32), nn.ReLU(),
            nn.Conv2d(32, 32, 3, padding=1), nn.BatchNorm2d(32), nn.ReLU(),
            nn.MaxPool2d(2),
            nn.Conv2d(32, 64, 3, padding=1), nn.BatchNorm2d(64), nn.ReLU(),
            nn.Conv2d(64, 64, 3, padding=1), nn.BatchNorm2d(64), nn.ReLU(),
            nn.AdaptiveAvgPool2d(1),
        )
        self.fc = nn.Linear(64, num_classes)

    def forward(self, x):
        x = self.features(x).flatten(1)
        return self.fc(x)


class ResBlock(nn.Module):
    def __init__(self, channels):
        super().__init__()
        self.conv1 = nn.Conv2d(channels, channels, 3, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(channels)
        self.conv2 = nn.Conv2d(channels, channels, 3, padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(channels)

    def forward(self, x):
        out = F.relu(self.bn1(self.conv1(x)))
        out = self.bn2(self.conv2(out))
        return F.relu(x + out)


class ResidualCNN(nn.Module):
    def __init__(self, num_classes=10):
        super().__init__()
        self.stem = nn.Sequential(nn.Conv2d(3, 32, 3, padding=1, bias=False), nn.BatchNorm2d(32), nn.ReLU())
        self.block1 = ResBlock(32)
        self.down = nn.Sequential(nn.Conv2d(32, 64, 3, stride=2, padding=1, bias=False), nn.BatchNorm2d(64), nn.ReLU())
        self.block2 = ResBlock(64)
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.fc = nn.Linear(64, num_classes)

    def forward(self, x):
        x = self.stem(x)
        x = self.block1(x)
        x = self.down(x)
        x = self.block2(x)
        return self.fc(self.pool(x).flatten(1))


class GradCAM:
    def __init__(self, model, target_layer):
        self.model = model
        self.activations = None
        self.gradients = None
        target_layer.register_forward_hook(self._save_act)
        target_layer.register_full_backward_hook(self._save_grad)

    def _save_act(self, module, inp, out):
        self.activations = out.detach()

    def _save_grad(self, module, grad_in, grad_out):
        self.gradients = grad_out[0].detach()

    def generate(self, input_tensor, class_idx=None):
        self.model.zero_grad()
        logits = self.model(input_tensor)
        if class_idx is None:
            class_idx = logits.argmax(dim=1).item()
        logits[0, class_idx].backward()

        weights = self.gradients.mean(dim=(2, 3), keepdim=True)
        cam = F.relu((weights * self.activations).sum(dim=1, keepdim=True))
        cam = F.interpolate(cam, size=input_tensor.shape[2:], mode="bilinear", align_corners=False)
        cam = cam.squeeze().cpu().numpy()
        cam = (cam - cam.min()) / (cam.max() - cam.min() + 1e-8)
        return cam, class_idx


def build_pretrained_mobilenet(mode="frozen", num_classes=10):
    model = models.mobilenet_v2(weights=models.MobileNet_V2_Weights.DEFAULT)
    for param in model.features.parameters():
        param.requires_grad = False
    if mode == "partial_finetune":
        for param in model.features[-3:].parameters():
            param.requires_grad = True
    model.classifier[1] = nn.Linear(model.last_channel, num_classes)
    return model


def train_epochs(model, train_loader, val_loader, epochs=5, lr=1e-3, device="cpu"):
    model.to(device)
    opt = torch.optim.AdamW(filter(lambda p: p.requires_grad, model.parameters()), lr=lr)
    for _ in range(epochs):
        model.train()
        for bx, by in train_loader:
            bx, by = bx.to(device), by.to(device)
            opt.zero_grad()
            F.cross_entropy(model(bx), by).backward()
            opt.step()

    model.eval()
    correct, total = 0, 0
    with torch.no_grad():
        for bx, by in val_loader:
            bx, by = bx.to(device), by.to(device)
            correct += (model(bx).argmax(1) == by).sum().item()
            total += by.size(0)
    return correct / total


if __name__ == "__main__":
    device = "cuda" if torch.cuda.is_available() else "cpu"
    tfm_train = transforms.Compose([
        transforms.RandomHorizontalFlip(),
        transforms.RandomCrop(32, padding=4),
        transforms.ToTensor(),
    ])
    tfm_val = transforms.ToTensor()

    train_ds = Subset(datasets.CIFAR10("./data", train=True, download=True, transform=tfm_train), range(4000))
    val_ds = Subset(datasets.CIFAR10("./data", train=False, download=True, transform=tfm_val), range(1000))
    train_loader = DataLoader(train_ds, batch_size=64, shuffle=True)
    val_loader = DataLoader(val_ds, batch_size=128)

    plain = PlainCNN()
    res = ResidualCNN()
    plain_acc = train_epochs(plain, train_loader, val_loader, epochs=5, device=device) * 100
    res_acc = train_epochs(res, train_loader, val_loader, epochs=5, device=device) * 100
    print(f"PlainCNN Val Acc:    {plain_acc:.2f}%")
    print(f"ResidualCNN Val Acc: {res_acc:.2f}%")

    plt.figure(figsize=(6, 4.2))
    plt.bar(["PlainCNN", "ResidualCNN"], [plain_acc, res_acc], color=["#4e79a7", "#59a14f"])
    plt.title("Week 5: CIFAR-10 Validation Accuracy")
    plt.ylabel("Validation Accuracy (%)")
    plt.ylim(0, 100)
    plt.grid(axis="y", alpha=0.3)
    plt.tight_layout()
    plt.savefig("week05_cifar_results.png", dpi=150)
    plt.close()
    print("Saved CIFAR-10 accuracy chart to week05_cifar_results.png")

    sample_img, _ = val_ds[0]
    cam_extractor = GradCAM(res, res.block2.conv2)
    cam_map, pred_cls = cam_extractor.generate(sample_img.unsqueeze(0).to(device))
    plt.imsave("week05_gradcam_sample.png", cam_map, cmap="jet")
    print(f"Saved Grad-CAM heatmap for predicted class {pred_cls} to week05_gradcam_sample.png")