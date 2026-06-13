from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np


plt.style.use("seaborn-v0_8-whitegrid")


def sigmoid(x):
    return 1 / (1 + np.exp(-x))


def sigmoid_grad(x):
    s = sigmoid(x)
    return s * (1 - s)


def tanh(x):
    return np.tanh(x)


def tanh_grad(x):
    t = np.tanh(x)
    return 1 - t**2


ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "images" / "sigmoid-tanh"
OUT.mkdir(parents=True, exist_ok=True)

x = np.linspace(-8, 8, 800)
x_zoom = np.linspace(-3, 3, 400)
layers = np.arange(1, 21)


def save(fig, name):
    fig.savefig(OUT / name, dpi=180, bbox_inches="tight")
    plt.close(fig)


fig, ax = plt.subplots(figsize=(10, 6))
ax.plot(x, sigmoid(x), label="Sigmoid", linewidth=2.5)
ax.plot(x, tanh(x), label="Tanh", linewidth=2.5)
ax.axhline(0, color="black", linewidth=1)
ax.axvline(0, color="black", linewidth=1)
ax.set_title("Sigmoid vs Tanh")
ax.set_xlabel("x")
ax.set_ylabel("activation(x)")
ax.legend()
save(fig, "activation-comparison.png")

fig, ax = plt.subplots(figsize=(10, 6))
ax.plot(x, sigmoid_grad(x), label="Sigmoid grad", linewidth=2.5)
ax.plot(x, tanh_grad(x), label="Tanh grad", linewidth=2.5)
ax.axhline(0, color="black", linewidth=1)
ax.axvline(0, color="black", linewidth=1)
ax.set_title("Derivative Comparison")
ax.set_xlabel("x")
ax.set_ylabel("d activation / dx")
ax.legend()
save(fig, "derivative-comparison.png")

fig, axes = plt.subplots(1, 2, figsize=(14, 5))
axes[0].plot(x, sigmoid(x), label="Sigmoid", linewidth=2.5)
axes[0].fill_between(x, sigmoid(x), where=(x < -4), alpha=0.2, label="left saturation")
axes[0].fill_between(x, sigmoid(x), where=(x > 4), alpha=0.2, label="right saturation")
axes[0].set_title("Sigmoid Saturation")
axes[0].set_xlabel("x")
axes[0].set_ylabel("activation(x)")
axes[0].legend()

axes[1].plot(x, tanh(x), label="Tanh", linewidth=2.5)
axes[1].fill_between(x, tanh(x), where=(x < -4), alpha=0.2, label="left saturation")
axes[1].fill_between(x, tanh(x), where=(x > 4), alpha=0.2, label="right saturation")
axes[1].set_title("Tanh Saturation")
axes[1].set_xlabel("x")
axes[1].set_ylabel("activation(x)")
axes[1].legend()
fig.tight_layout()
save(fig, "saturation-demo.png")

fig, ax = plt.subplots(figsize=(10, 6))
for g in [0.9, 0.5, 0.2, 0.05]:
    ax.plot(layers, g**layers, marker="o", label=f"gradient factor = {g}")
ax.set_title("How Small Gradients Shrink Across Layers")
ax.set_xlabel("number of layers")
ax.set_ylabel("remaining gradient scale")
ax.set_yscale("log")
ax.legend()
save(fig, "gradient-vanishing-demo.png")

fig, axes = plt.subplots(1, 2, figsize=(14, 5))
axes[0].plot(x_zoom, sigmoid(x_zoom), label="Sigmoid", linewidth=2.5)
axes[0].plot(x_zoom, tanh(x_zoom), label="Tanh", linewidth=2.5)
axes[0].axhline(0, color="black", linewidth=0.8)
axes[0].axvline(0, color="black", linewidth=0.8)
axes[0].set_title("Function Zoom Near x = 0")
axes[0].set_xlabel("x")
axes[0].set_ylabel("activation(x)")
axes[0].legend()

axes[1].plot(x_zoom, sigmoid_grad(x_zoom), label="Sigmoid grad", linewidth=2.5)
axes[1].plot(x_zoom, tanh_grad(x_zoom), label="Tanh grad", linewidth=2.5)
axes[1].axhline(0, color="black", linewidth=0.8)
axes[1].axvline(0, color="black", linewidth=0.8)
axes[1].set_title("Derivative Zoom Near x = 0")
axes[1].set_xlabel("x")
axes[1].set_ylabel("gradient")
axes[1].legend()
fig.tight_layout()
save(fig, "zoom-near-zero.png")
