from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np


plt.style.use("seaborn-v0_8-whitegrid")


def leaky_relu(x, alpha=0.1):
    return np.where(x >= 0, x, alpha * x)


def leaky_relu_grad(x, alpha=0.1):
    return np.where(x >= 0, 1.0, alpha)


def prelu(x, alpha=0.25):
    return np.where(x >= 0, x, alpha * x)


def prelu_grad(x, alpha=0.25):
    return np.where(x >= 0, 1.0, alpha)


def gelu(x):
    return 0.5 * x * (1 + np.tanh(np.sqrt(2 / np.pi) * (x + 0.044715 * x**3)))


def gelu_grad_numeric(x):
    dx = x[1] - x[0]
    return np.gradient(gelu(x), dx)


ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "images" / "leaky-relu-prelu-gelu"
OUT.mkdir(parents=True, exist_ok=True)

x = np.linspace(-6, 6, 800)
x_zoom = np.linspace(-2, 2, 400)


def save(fig, name):
    fig.savefig(OUT / name, dpi=180, bbox_inches="tight")
    plt.close(fig)


fig, ax = plt.subplots(figsize=(10, 6))
ax.plot(x, leaky_relu(x), label="Leaky ReLU (alpha=0.1)", linewidth=2.5)
ax.plot(x, prelu(x), label="PReLU (alpha=0.25)", linewidth=2.5)
ax.plot(x, gelu(x), label="GELU", linewidth=2.5)
ax.axhline(0, color="black", linewidth=1)
ax.axvline(0, color="black", linewidth=1)
ax.set_title("Leaky ReLU vs PReLU vs GELU")
ax.set_xlabel("x")
ax.set_ylabel("activation(x)")
ax.legend()
save(fig, "activation-comparison.png")

fig, ax = plt.subplots(figsize=(10, 6))
ax.plot(x, leaky_relu_grad(x), label="Leaky ReLU grad", linewidth=2.5)
ax.plot(x, prelu_grad(x), label="PReLU grad", linewidth=2.5)
ax.plot(x, gelu_grad_numeric(x), label="GELU grad", linewidth=2.5)
ax.axhline(0, color="black", linewidth=1)
ax.axvline(0, color="black", linewidth=1)
ax.set_title("Derivative Comparison")
ax.set_xlabel("x")
ax.set_ylabel("d activation / dx")
ax.legend()
save(fig, "derivative-comparison.png")

fig, axes = plt.subplots(1, 2, figsize=(14, 5))
axes[0].plot(x_zoom, leaky_relu(x_zoom), label="Leaky ReLU", linewidth=2.5)
axes[0].plot(x_zoom, prelu(x_zoom), label="PReLU", linewidth=2.5)
axes[0].plot(x_zoom, gelu(x_zoom), label="GELU", linewidth=2.5)
axes[0].axhline(0, color="black", linewidth=0.8)
axes[0].axvline(0, color="black", linewidth=0.8)
axes[0].set_title("Function Zoom Near x = 0")
axes[0].set_xlabel("x")
axes[0].set_ylabel("activation(x)")
axes[0].legend()

axes[1].plot(x_zoom, leaky_relu_grad(x_zoom), label="Leaky ReLU grad", linewidth=2.5)
axes[1].plot(x_zoom, prelu_grad(x_zoom), label="PReLU grad", linewidth=2.5)
axes[1].plot(x_zoom, gelu_grad_numeric(x_zoom), label="GELU grad", linewidth=2.5)
axes[1].axhline(0, color="black", linewidth=0.8)
axes[1].axvline(0, color="black", linewidth=0.8)
axes[1].set_title("Derivative Zoom Near x = 0")
axes[1].set_xlabel("x")
axes[1].set_ylabel("gradient")
axes[1].legend()
fig.tight_layout()
save(fig, "zoom-near-zero.png")

fig, axes = plt.subplots(1, 2, figsize=(14, 5), sharey=True)
axes[0].plot(x, leaky_relu(x), label="Leaky ReLU", linewidth=2.5)
axes[0].plot(x, prelu(x), label="PReLU", linewidth=2.5)
axes[0].set_title("Learned vs Fixed Negative Slope")
axes[0].set_xlabel("x")
axes[0].set_ylabel("activation(x)")
axes[0].legend()

negative_x = np.linspace(-6, 0, 300)
axes[1].plot(negative_x, leaky_relu(negative_x), label="Leaky ReLU", linewidth=2.5)
axes[1].plot(negative_x, prelu(negative_x), label="PReLU", linewidth=2.5)
axes[1].set_title("Negative Side Detail")
axes[1].set_xlabel("x")
axes[1].legend()
fig.tight_layout()
save(fig, "negative-slope-detail.png")

fig, ax = plt.subplots(figsize=(10, 6))
ax.plot(x, gelu(x), label="GELU", linewidth=2.5)
ax.plot(x, x * (x > 0), label="ReLU reference", linewidth=2.5, linestyle="--")
ax.axhline(0, color="black", linewidth=1)
ax.axvline(0, color="black", linewidth=1)
ax.set_title("GELU Compared with ReLU")
ax.set_xlabel("x")
ax.set_ylabel("activation(x)")
ax.legend()
save(fig, "gelu-vs-relu.png")
