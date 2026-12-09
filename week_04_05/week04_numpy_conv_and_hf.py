"""
Weeks 4-5 (Part 1): Hugging Face Hub Intro + NumPy Convolution & Max-Pooling
- Demonstrates inspecting Hugging Face datasets and model cards.
- Implements 2D Convolution and 2D Max-Pooling from scratch in NumPy with configurable kernel size, stride, and padding.
- Saves a visual summary of convolution & max-pooling feature maps to week04_conv_pool.png.
"""

import matplotlib.pyplot as plt
import numpy as np


def inspect_huggingface_hub():
    try:
        from datasets import load_dataset_builder
        from huggingface_hub import HfApi

        api = HfApi()
        info = api.model_info("google/mobilenet_v2_1.0_224")
        print("HF Model Card ID:", info.id)
        print("HF Model Tags:   ", info.tags[:6])

        ds_builder = load_dataset_builder("cifar10")
        print("HF Dataset Info: ", ds_builder.info.description[:140].strip(), "...")
    except Exception as e:
        print(f"HF Hub check skipped (requires internet/packages): {e}")


def conv2d_numpy(image, kernel, stride=1, padding=0):
    """
    image: (H, W)
    kernel: (kH, kW)
    """
    if padding > 0:
        img_pad = np.pad(image, ((padding, padding), (padding, padding)), mode="constant")
    else:
        img_pad = image

    H, W = img_pad.shape
    kH, kW = kernel.shape
    out_h = (H - kH) // stride + 1
    out_w = (W - kW) // stride + 1
    out = np.zeros((out_h, out_w), dtype=float)

    for i in range(out_h):
        for j in range(out_w):
            patch = img_pad[i * stride : i * stride + kH, j * stride : j * stride + kW]
            out[i, j] = np.sum(patch * kernel)
    return out


def maxpool2d_numpy(feature_map, pool_size=2, stride=2):
    H, W = feature_map.shape
    out_h = (H - pool_size) // stride + 1
    out_w = (W - pool_size) // stride + 1
    out = np.zeros((out_h, out_w), dtype=float)

    for i in range(out_h):
        for j in range(out_w):
            patch = feature_map[i * stride : i * stride + pool_size, j * stride : j * stride + pool_size]
            out[i, j] = np.max(patch)
    return out


def save_week4_plot(img, conv_map, pool_map, save_path="week04_conv_pool.png"):
    fig, axes = plt.subplots(1, 3, figsize=(12, 4))
    titles_data = [
        ("Input Image (6x6)", img),
        ("Sobel-X Conv (s=1, p=1)", conv_map),
        ("MaxPool 2x2 (s=2)", pool_map),
    ]
    for ax, (title, arr) in zip(axes, titles_data):
        im = ax.imshow(arr, cmap="viridis")
        ax.set_title(f"{title}\nshape={arr.shape}")
        ax.set_xticks(range(arr.shape[1]))
        ax.set_yticks(range(arr.shape[0]))
        plt.colorbar(im, ax=ax, fraction=0.046, pad=0.04)

    plt.tight_layout()
    plt.savefig(save_path, dpi=150)
    plt.close(fig)
    print(f"Saved Week 4 plot to {save_path}")


if __name__ == "__main__":
    inspect_huggingface_hub()

    img = np.arange(1, 37, dtype=float).reshape(6, 6)
    sobel_x = np.array([[-1, 0, 1], [-2, 0, 2], [-1, 0, 1]], dtype=float)

    last_conv, last_pool = None, None
    for stride, pad in [(1, 0), (1, 1), (2, 1)]:
        conv_out = conv2d_numpy(img, sobel_x, stride=stride, padding=pad)
        pool_out = maxpool2d_numpy(conv_out, pool_size=2, stride=2)
        print(f"stride={stride}, pad={pad} -> Conv shape: {conv_out.shape}, MaxPool shape: {pool_out.shape}")
        if (stride, pad) == (1, 1):
            last_conv, last_pool = conv_out, pool_out

    if last_conv is not None and last_pool is not None:
        save_week4_plot(img, last_conv, last_pool)