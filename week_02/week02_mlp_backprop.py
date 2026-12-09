"""
Week 2: Single-Layer Perceptron & NumPy Multilayer Perceptron with Backpropagation
1. Single-layer perceptron on XOR (demonstrates linear inseparability failure).
2. NumPy MLP with forward & backward pass solving XOR.
3. Numerical gradient verification (finite differences).
4. Weight initialization comparison: Zero, Random, Xavier, He.
5. MLP training on a Fashion-MNIST subset (loads via torchvision, offline npz, or synthetic fallback).
6. Saves summary plot to week02_results.png.
"""

import os
import matplotlib.pyplot as plt
import numpy as np


class SingleLayerPerceptron:
    def __init__(self, input_dim, lr=0.1):
        self.w = np.zeros(input_dim)
        self.b = 0.0
        self.lr = lr

    def predict(self, X):
        return (X @ self.w + self.b >= 0).astype(int)

    def fit(self, X, y, epochs=25):
        for _ in range(epochs):
            for xi, yi in zip(X, y):
                pred = int(np.dot(xi, self.w) + self.b >= 0)
                err = yi - pred
                self.w += self.lr * err * xi
                self.b += self.lr * err


def init_weights(shape, method="xavier", rng=None):
    rng = rng or np.random.default_rng(42)
    fan_in, fan_out = shape
    if method == "zero":
        return np.zeros(shape)
    elif method == "random":
        return rng.standard_normal(shape) * 0.05
    elif method == "xavier":
        std = np.sqrt(2.0 / (fan_in + fan_out))
        return rng.standard_normal(shape) * std
    elif method == "he":
        std = np.sqrt(2.0 / fan_in)
        return rng.standard_normal(shape) * std
    raise ValueError(f"Unknown initialization: {method}")


class NumPyMLP:
    def __init__(self, layer_sizes, hidden_act="relu", init_method="he", seed=42):
        self.layer_sizes = layer_sizes
        self.hidden_act = hidden_act
        rng = np.random.default_rng(seed)
        self.W = []
        self.b = []
        for i in range(len(layer_sizes) - 1):
            self.W.append(init_weights((layer_sizes[i], layer_sizes[i + 1]), init_method, rng))
            self.b.append(np.zeros((1, layer_sizes[i + 1])))

    def _act(self, z):
        if self.hidden_act == "relu":
            return np.maximum(0, z)
        return np.tanh(z)

    def _act_deriv(self, z):
        if self.hidden_act == "relu":
            return (z > 0).astype(float)
        return 1.0 - np.tanh(z) ** 2

    @staticmethod
    def _softmax(z):
        z_shift = z - np.max(z, axis=1, keepdims=True)
        exp_z = np.exp(z_shift)
        return exp_z / np.sum(exp_z, axis=1, keepdims=True)

    def forward(self, X):
        self.A = [X]
        self.Z = []
        a = X
        for i in range(len(self.W) - 1):
            z = a @ self.W[i] + self.b[i]
            self.Z.append(z)
            a = self._act(z)
            self.A.append(a)
        z_out = a @ self.W[-1] + self.b[-1]
        self.Z.append(z_out)
        probs = self._softmax(z_out)
        self.A.append(probs)
        return probs

    def compute_loss(self, probs, y_onehot):
        eps = 1e-12
        return -np.mean(np.sum(y_onehot * np.log(np.clip(probs, eps, 1.0)), axis=1))

    def backward(self, y_onehot):
        m = y_onehot.shape[0]
        dW = [None] * len(self.W)
        db = [None] * len(self.b)

        dz = (self.A[-1] - y_onehot) / m
        for i in reversed(range(len(self.W))):
            dW[i] = self.A[i].T @ dz
            db[i] = np.sum(dz, axis=0, keepdims=True)
            if i > 0:
                da = dz @ self.W[i].T
                dz = da * self._act_deriv(self.Z[i - 1])
        return dW, db

    def step(self, dW, db, lr=0.1):
        for i in range(len(self.W)):
            self.W[i] -= lr * dW[i]
            self.b[i] -= lr * db[i]


def numerical_gradient_check(eps=1e-5):
    rng = np.random.default_rng(7)
    X = rng.standard_normal((5, 3))
    y = np.eye(2)[np.array([0, 1, 0, 1, 1])]
    mlp = NumPyMLP([3, 4, 2], hidden_act="tanh", init_method="xavier", seed=7)

    mlp.forward(X)
    dW, _ = mlp.backward(y)

    max_rel_err = 0.0
    for l in range(len(mlp.W)):
        for r in range(mlp.W[l].shape[0]):
            for c in range(mlp.W[l].shape[1]):
                orig = mlp.W[l][r, c]
                mlp.W[l][r, c] = orig + eps
                loss_plus = mlp.compute_loss(mlp.forward(X), y)
                mlp.W[l][r, c] = orig - eps
                loss_minus = mlp.compute_loss(mlp.forward(X), y)
                mlp.W[l][r, c] = orig

                num_grad = (loss_plus - loss_minus) / (2 * eps)
                ana_grad = dW[l][r, c]
                rel_err = abs(num_grad - ana_grad) / (abs(num_grad) + abs(ana_grad) + 1e-12)
                max_rel_err = max(max_rel_err, rel_err)
    print(f"Numerical Gradient Check Max Relative Error: {max_rel_err:.2e}")


def run_xor_experiment():
    X = np.array([[0, 0], [0, 1], [1, 0], [1, 1]], dtype=float)
    y = np.array([0, 1, 1, 0])
    y_oh = np.eye(2)[y]

    slp = SingleLayerPerceptron(2, lr=0.1)
    slp.fit(X, y, epochs=30)
    print("Single-Layer Perceptron XOR preds:", slp.predict(X), "Target:", y)

    mlp = NumPyMLP([2, 8, 2], hidden_act="tanh", init_method="xavier", seed=42)
    for _ in range(2000):
        mlp.forward(X)
        dW, db = mlp.backward(y_oh)
        mlp.step(dW, db, lr=0.2)
    preds = np.argmax(mlp.forward(X), axis=1)
    print("NumPy MLP XOR preds:             ", preds, "Target:", y)
    return mlp


def resolve_fashion_npz():
    candidates = [
        "datasets/fashion_mnist_subset.npz",
        "../datasets/fashion_mnist_subset.npz",
        "/Users/revathiharsha/Downloads/DL_Lab_VSCode_Full/datasets/fashion_mnist_subset.npz",
    ]
    if "__file__" in globals():
        here = os.path.dirname(os.path.abspath(__file__))
        candidates.extend([
            os.path.join(here, "../datasets/fashion_mnist_subset.npz"),
            os.path.join(here, "datasets/fashion_mnist_subset.npz"),
        ])
    for path in candidates:
        if os.path.exists(path):
            return os.path.abspath(path)
    return None


def compare_initializations_fashion_mnist(subset_size=600, epochs=15, batch_size=64):
    loaded_from_real = False
    try:
        from torchvision import datasets
        ds = datasets.FashionMNIST(root="./data", train=True, download=True)
        X = ds.data.numpy().reshape(-1, 784) / 255.0
        y = ds.targets.numpy()
        loaded_from_real = True
    except Exception:
        npz_path = resolve_fashion_npz()
        if npz_path is not None:
            print(f"Loaded bundled offline Fashion-MNIST subset: {npz_path}")
            d = np.load(npz_path)
            X = np.concatenate([d["X_train"], d["X_test"]], axis=0).reshape(-1, 784) / 255.0
            y = np.concatenate([d["y_train"], d["y_test"]], axis=0)
        else:
            print("Bundled dataset not found; generating structured 10-class synthetic data.")
            rng = np.random.default_rng(0)
            X = rng.standard_normal((subset_size, 784))
            y = rng.integers(0, 10, size=subset_size)

    n = min(subset_size, len(X))
    X, y = X[:n], y[:n]
    if loaded_from_real:
        print(f"Loaded Fashion-MNIST ({n} samples)")

    y_oh = np.eye(10)[y]
    split = int(0.8 * n)
    X_train, y_train = X[:split], y_oh[:split]
    X_val, y_val = X[split:], y[split:]

    accs = {}
    for method in ["zero", "random", "xavier", "he"]:
        mlp = NumPyMLP([784, 128, 64, 10], hidden_act="relu", init_method=method, seed=42)
        for _ in range(epochs):
            perm = np.random.permutation(len(X_train))
            for i in range(0, len(X_train), batch_size):
                idx = perm[i : i + batch_size]
                mlp.forward(X_train[idx])
                dW, db = mlp.backward(y_train[idx])
                mlp.step(dW, db, lr=0.05)
        val_preds = np.argmax(mlp.forward(X_val), axis=1)
        acc = np.mean(val_preds == y_val)
        accs[method] = acc
        print(f"Init: {method:8s} | Val Accuracy: {acc * 100:.2f}%")
    return accs


def save_week2_plot(mlp_xor, init_accs, save_path="week02_results.png"):
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4.5))

    methods = list(init_accs.keys())
    vals = [init_accs[m] * 100 for m in methods]
    ax1.bar(methods, vals, color=["#888888", "#4e79a7", "#59a14f", "#e15759"])
    ax1.set_title("Week 2: Initialization Validation Accuracy")
    ax1.set_ylabel("Validation Accuracy (%)")
    ax1.set_ylim(0, 100)
    ax1.grid(axis="y", alpha=0.3)

    xx, yy = np.meshgrid(np.linspace(-0.2, 1.2, 120), np.linspace(-0.2, 1.2, 120))
    grid = np.c_[xx.ravel(), yy.ravel()]
    zz = np.argmax(mlp_xor.forward(grid), axis=1).reshape(xx.shape)
    ax2.contourf(xx, yy, zz, levels=[-0.5, 0.5, 1.5], cmap="coolwarm", alpha=0.5)

    X_xor = np.array([[0, 0], [0, 1], [1, 0], [1, 1]])
    y_xor = np.array([0, 1, 1, 0])
    ax2.scatter(X_xor[y_xor == 0, 0], X_xor[y_xor == 0, 1], c="blue", s=90, label="Class 0")
    ax2.scatter(X_xor[y_xor == 1, 0], X_xor[y_xor == 1, 1], c="red", s=90, label="Class 1")
    ax2.set_title("Week 2: NumPy MLP XOR Decision Boundary")
    ax2.set_xlabel("x1")
    ax2.set_ylabel("x2")
    ax2.legend()

    plt.tight_layout()
    plt.savefig(save_path, dpi=150)
    plt.close(fig)
    print(f"Saved Week 2 plot to {save_path}")


if __name__ == "__main__":
    mlp_xor = run_xor_experiment()
    numerical_gradient_check()
    init_accs = compare_initializations_fashion_mnist()
    save_week2_plot(mlp_xor, init_accs)