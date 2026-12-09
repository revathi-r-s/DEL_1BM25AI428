"""
Week 1: Basic Neuron and Activation Functions
- Artificial neuron with configurable inputs, weights, bias, and activation functions.
- Visualizes Sigmoid, Tanh, ReLU, Leaky ReLU, GELU, and SiLU along with their derivatives.
- Investigates gradient flow across deep chains of layers.
"""

import numpy as np
import matplotlib.pyplot as plt
from math import sqrt, pi


class ActivationFunctions:
    @staticmethod
    def sigmoid(z):
        z_clip = np.clip(z, -500, 500)
        return 1.0 / (1.0 + np.exp(-z_clip))

    @staticmethod
    def sigmoid_deriv(z):
        s = ActivationFunctions.sigmoid(z)
        return s * (1.0 - s)

    @staticmethod
    def tanh(z):
        return np.tanh(z)

    @staticmethod
    def tanh_deriv(z):
        return 1.0 - np.tanh(z) ** 2

    @staticmethod
    def relu(z):
        return np.maximum(0.0, z)

    @staticmethod
    def relu_deriv(z):
        return (z > 0).astype(float)

    @staticmethod
    def leaky_relu(z, alpha=0.05):
        return np.where(z > 0, z, alpha * z)

    @staticmethod
    def leaky_relu_deriv(z, alpha=0.05):
        return np.where(z > 0, 1.0, alpha)

    @staticmethod
    def gelu(z):
        # Hendrycks & Gimpel tanh approximation
        c = sqrt(2.0 / pi)
        return 0.5 * z * (1.0 + np.tanh(c * (z + 0.044715 * (z ** 3))))

    @staticmethod
    def gelu_deriv(z, eps=1e-6):
        return (ActivationFunctions.gelu(z + eps) - ActivationFunctions.gelu(z - eps)) / (2 * eps)

    @staticmethod
    def silu(z):
        return z * ActivationFunctions.sigmoid(z)

    @staticmethod
    def silu_deriv(z):
        s = ActivationFunctions.sigmoid(z)
        return s + z * s * (1.0 - s)


class ArtificialNeuron:
    def __init__(self, weights, bias=0.0, activation="relu"):
        self.weights = np.asarray(weights, dtype=float)
        self.bias = float(bias)
        self.activation_name = activation.lower()
        self.act_map = {
            "sigmoid": (ActivationFunctions.sigmoid, ActivationFunctions.sigmoid_deriv),
            "tanh": (ActivationFunctions.tanh, ActivationFunctions.tanh_deriv),
            "relu": (ActivationFunctions.relu, ActivationFunctions.relu_deriv),
            "leaky_relu": (ActivationFunctions.leaky_relu, ActivationFunctions.leaky_relu_deriv),
            "gelu": (ActivationFunctions.gelu, ActivationFunctions.gelu_deriv),
            "silu": (ActivationFunctions.silu, ActivationFunctions.silu_deriv),
        }
        if self.activation_name not in self.act_map:
            raise ValueError(f"Unsupported activation: {activation}")

    def forward(self, x):
        x = np.asarray(x, dtype=float)
        z = np.dot(x, self.weights) + self.bias
        fn, deriv = self.act_map[self.activation_name]
        return z, fn(z), deriv(z)


def plot_activations_and_derivatives(save_path="week01_activations.png"):
    z = np.linspace(-5, 5, 1000)
    activations = [
        ("Sigmoid", ActivationFunctions.sigmoid, ActivationFunctions.sigmoid_deriv),
        ("Tanh", ActivationFunctions.tanh, ActivationFunctions.tanh_deriv),
        ("ReLU", ActivationFunctions.relu, ActivationFunctions.relu_deriv),
        ("Leaky ReLU (0.05)", ActivationFunctions.leaky_relu, ActivationFunctions.leaky_relu_deriv),
        ("GELU", ActivationFunctions.gelu, ActivationFunctions.gelu_deriv),
        ("SiLU (Swish)", ActivationFunctions.silu, ActivationFunctions.silu_deriv),
    ]

    fig, axes = plt.subplots(2, 3, figsize=(15, 8))
    axes = axes.flatten()
    for ax, (name, fn, dfn) in zip(axes, activations):
        ax.plot(z, fn(z), label=f"{name}(z)", linewidth=2)
        ax.plot(z, dfn(z), "--", label=f"{name}'(z)", linewidth=1.8)
        ax.axhline(0, color="gray", linewidth=0.6)
        ax.axvline(0, color="gray", linewidth=0.6)
        ax.set_title(name)
        ax.legend()
        ax.grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig(save_path, dpi=150)
    print(f"Saved activation plot to {save_path}")


def investigate_gradient_flow(depth=12, width=64, seed=42, save_path="week01_gradient_flow.png"):
    rng = np.random.default_rng(seed)
    x = rng.standard_normal((128, width))
    weights = [rng.standard_normal((width, width)) * np.sqrt(1.0 / width) for _ in range(depth)]

    act_fns = {
        "Sigmoid": (ActivationFunctions.sigmoid, ActivationFunctions.sigmoid_deriv),
        "Tanh": (ActivationFunctions.tanh, ActivationFunctions.tanh_deriv),
        "ReLU": (ActivationFunctions.relu, ActivationFunctions.relu_deriv),
        "Leaky ReLU": (ActivationFunctions.leaky_relu, ActivationFunctions.leaky_relu_deriv),
        "GELU": (ActivationFunctions.gelu, ActivationFunctions.gelu_deriv),
        "SiLU": (ActivationFunctions.silu, ActivationFunctions.silu_deriv),
    }

    plt.figure(figsize=(10, 6))
    for name, (fn, dfn) in act_fns.items():
        h = x.copy()
        zs = []
        for W in weights:
            z = h @ W
            zs.append(z)
            h = fn(z)

        grad = np.ones_like(h)
        grad_norms = []
        for l in reversed(range(depth)):
            grad = grad * dfn(zs[l])
            grad_norms.append(np.linalg.norm(grad) / grad.shape[0])
            grad = grad @ weights[l].T

        grad_norms.reverse()
        plt.plot(range(1, depth + 1), grad_norms, marker="o", label=name)

    plt.yscale("log")
    plt.xlabel("Layer Index (1 = Input-side, 12 = Output-side)")
    plt.ylabel("Mean Gradient Norm (log scale)")
    plt.title("Gradient Flow Across a 12-Layer Network")
    plt.grid(True, alpha=0.3)
    plt.legend()
    plt.tight_layout()
    plt.savefig(save_path, dpi=150)
    print(f"Saved gradient flow plot to {save_path}")


if __name__ == "__main__":
    x_sample = [1.5, -2.0, 0.7]
    w_sample = [0.4, -0.8, 1.2]
    for act in ["sigmoid", "tanh", "relu", "leaky_relu", "gelu", "silu"]:
        neuron = ArtificialNeuron(w_sample, bias=0.1, activation=act)
        z, a, da = neuron.forward(x_sample)
        print(f"{act:10s} | z={z:+.4f} | out={a:+.4f} | grad={da:+.4f}")

    plot_activations_and_derivatives()
    investigate_gradient_flow()
