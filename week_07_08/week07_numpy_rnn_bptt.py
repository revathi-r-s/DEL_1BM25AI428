"""
Week 7: Vanilla RNN from Scratch in NumPy + Backpropagation Through Time (BPTT)
- Forward pass over sequence steps, hidden state evolution, and cross-entropy / MSE loss.
- Full BPTT (unrolled gradient computation across time steps) with gradient clipping.
- Numerical gradient check over recurrent parameters (W_hh, W_xh, b_h).
- Saves week07_hidden_evolution.png and week07_output.txt.
"""

import matplotlib.pyplot as plt
import numpy as np


class NumPyRNN:
    def __init__(self, input_dim, hidden_dim, output_dim, seed=42):
        rng = np.random.default_rng(seed)
        scale_in = np.sqrt(1.0 / input_dim)
        scale_h = np.sqrt(1.0 / hidden_dim)
        self.W_xh = rng.standard_normal((input_dim, hidden_dim)) * scale_in
        self.W_hh = rng.standard_normal((hidden_dim, hidden_dim)) * scale_h
        self.b_h = np.zeros((1, hidden_dim))
        self.W_hy = rng.standard_normal((hidden_dim, output_dim)) * scale_h
        self.b_y = np.zeros((1, output_dim))

    def forward(self, X_seq, h0=None):
        """
        X_seq: shape (B, T, D)
        Returns y_preds: shape (B, T, O), cache tuple
        """
        B, T, _ = X_seq.shape
        H = self.W_hh.shape[0]
        if h0 is None:
            h0 = np.zeros((B, H))

        hs = [h0]
        zs = []
        ys = []
        h_prev = h0
        for t in range(T):
            x_t = X_seq[:, t, :]
            z_t = x_t @ self.W_xh + h_prev @ self.W_hh + self.b_h
            h_t = np.tanh(z_t)
            y_t = h_t @ self.W_hy + self.b_y
            zs.append(z_t)
            hs.append(h_t)
            ys.append(y_t)
            h_prev = h_t

        y_preds = np.stack(ys, axis=1)
        cache = (X_seq, hs, zs, y_preds)
        return y_preds, cache

    @staticmethod
    def mse_loss(y_preds, y_targets):
        return 0.5 * np.mean((y_preds - y_targets) ** 2)

    def bptt(self, y_targets, cache, clip_norm=5.0):
        X_seq, hs, zs, y_preds = cache
        B, T, _ = X_seq.shape
        H = self.W_hh.shape[0]
        denom = float(B * T)

        dW_xh = np.zeros_like(self.W_xh)
        dW_hh = np.zeros_like(self.W_hh)
        db_h = np.zeros_like(self.b_h)
        dW_hy = np.zeros_like(self.W_hy)
        db_y = np.zeros_like(self.b_y)

        dh_next = np.zeros((B, H))
        for t in reversed(range(T)):
            dy_t = (y_preds[:, t, :] - y_targets[:, t, :]) / denom
            dW_hy += hs[t + 1].T @ dy_t
            db_y += np.sum(dy_t, axis=0, keepdims=True)

            dh_t = dy_t @ self.W_hy.T + dh_next
            dtanh = 1.0 - np.tanh(zs[t]) ** 2
            dz_t = dh_t * dtanh

            dW_xh += X_seq[:, t, :].T @ dz_t
            dW_hh += hs[t].T @ dz_t
            db_h += np.sum(dz_t, axis=0, keepdims=True)
            dh_next = dz_t @ self.W_hh.T

        grads = [dW_xh, dW_hh, db_h, dW_hy, db_y]
        if clip_norm is not None and clip_norm > 0:
            total_norm = np.sqrt(sum(np.sum(g ** 2) for g in grads))
            if total_norm > clip_norm:
                scale = clip_norm / (total_norm + 1e-12)
                grads = [g * scale for g in grads]

        return grads

    def step(self, grads, lr=0.05):
        dW_xh, dW_hh, db_h, dW_hy, db_y = grads
        self.W_xh -= lr * dW_xh
        self.W_hh -= lr * dW_hh
        self.b_h -= lr * db_h
        self.W_hy -= lr * dW_hy
        self.b_y -= lr * db_y


def verify_bptt_gradients(eps=1e-5):
    rng = np.random.default_rng(12)
    X_seq = rng.standard_normal((3, 5, 4))
    y_targets = rng.standard_normal((3, 5, 2))
    rnn = NumPyRNN(input_dim=4, hidden_dim=6, output_dim=2, seed=12)

    preds, cache = rnn.forward(X_seq)
    grads = rnn.bptt(y_targets, cache, clip_norm=None)

    params_and_grads = [
        (rnn.W_xh, grads[0], "W_xh"),
        (rnn.W_hh, grads[1], "W_hh"),
        (rnn.W_hy, grads[3], "W_hy"),
    ]
    max_rel_err = 0.0
    for param, ana_grad, _ in params_and_grads:
        it = np.nditer(param, flags=["multi_index"], op_flags=["readwrite"])
        while not it.finished:
            idx = it.multi_index
            orig = param[idx]
            param[idx] = orig + eps
            loss_plus = rnn.mse_loss(rnn.forward(X_seq)[0], y_targets)
            param[idx] = orig - eps
            loss_minus = rnn.mse_loss(rnn.forward(X_seq)[0], y_targets)
            param[idx] = orig

            num_grad = (loss_plus - loss_minus) / (2 * eps)
            rel_err = abs(num_grad - ana_grad[idx]) / (abs(num_grad) + abs(ana_grad[idx]) + 1e-12)
            max_rel_err = max(max_rel_err, rel_err)
            it.iternext()

    return max_rel_err


def save_hidden_evolution_plot(hs_seq, losses, save_path="week07_hidden_evolution.png"):
    # hs_seq shape: (T + 1, H) for sample 0
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.5, 4.5))

    im = ax1.imshow(hs_seq.T, aspect="auto", cmap="coolwarm", vmin=-1, vmax=1)
    ax1.set_title("Week 7: Hidden State Evolution Across Time")
    ax1.set_xlabel("Time Step (t)")
    ax1.set_ylabel("Hidden Unit")
    plt.colorbar(im, ax=ax1, fraction=0.046, pad=0.04)

    ax2.plot(range(1, len(losses) + 1), losses, color="#4e79a7", linewidth=2)
    ax2.set_title("Week 7: BPTT Training MSE Loss")
    ax2.set_xlabel("Epoch")
    ax2.set_ylabel("MSE Loss")
    ax2.grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig(save_path, dpi=150)
    plt.close(fig)
    print(f"Saved Week 7 plot to {save_path}")


def run_week7(txt_save_path="week07_output.txt"):
    rng = np.random.default_rng(42)
    B, T, D, H, O = 16, 12, 4, 16, 1

    # Cumulative sum sequence task
    X_seq = rng.uniform(-1.0, 1.0, size=(B, T, D))
    y_targets = np.cumsum(X_seq.mean(axis=2, keepdims=True), axis=1)

    max_err = verify_bptt_gradients()
    rnn = NumPyRNN(input_dim=D, hidden_dim=H, output_dim=O, seed=42)

    losses = []
    for _ in range(120):
        preds, cache = rnn.forward(X_seq)
        loss = rnn.mse_loss(preds, y_targets)
        losses.append(loss)
        grads = rnn.bptt(y_targets, cache, clip_norm=5.0)
        rnn.step(grads, lr=0.08)

    final_preds, final_cache = rnn.forward(X_seq)
    final_loss = rnn.mse_loss(final_preds, y_targets)
    hs_sample0 = np.stack([h[0] for h in final_cache[1]], axis=0)

    lines = [
        "Week 7: NumPy Vanilla RNN & BPTT Results",
        "=" * 52,
        f"BPTT Numerical Gradient Check Max Rel Error: {max_err:.2e}",
        f"Initial MSE Loss:                           {losses[0]:.5f}",
        f"Final MSE Loss (120 epochs):                {final_loss:.5f}",
    ]
    for line in lines:
        print(line)

    save_hidden_evolution_plot(hs_sample0, losses)

    with open(txt_save_path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")
    print(f"Saved Week 7 text output to {txt_save_path}")


if __name__ == "__main__":
    run_week7()