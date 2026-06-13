from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np


plt.style.use("seaborn-v0_8-whitegrid")


def relu(x):
    return np.maximum(0, x)


def relu_grad(x):
    grad = np.zeros_like(x)
    grad[x > 0] = 1.0
    return grad


def sigmoid(x):
    return 1 / (1 + np.exp(-x))


def swish(x):
    return x * sigmoid(x)


def swish_grad(x):
    s = sigmoid(x)
    return s + x * s * (1 - s)


def relu6(x):
    return np.minimum(np.maximum(0, x), 6)


def hard_swish(x):
    return x * relu6(x + 3) / 6


def hard_swish_grad(x):
    grad = np.zeros_like(x, dtype=float)
    middle = (x > -3) & (x < 3)
    grad[middle] = x[middle] / 3 + 0.5
    grad[x >= 3] = 1.0
    return grad


ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "images" / "relu-swish-hard-swish"
OUT.mkdir(parents=True, exist_ok=True)

x = np.linspace(-6, 6, 600)
x_zoom = np.linspace(-2, 2, 400)
x_demo = np.linspace(-4, 4, 400)


def save(fig, name):
    fig.savefig(OUT / name, dpi=180, bbox_inches="tight")
    plt.close(fig)


fig, ax = plt.subplots(figsize=(10, 6))
ax.plot(x, relu(x), label="ReLU", linewidth=2.5)
ax.plot(x, swish(x), label="Swish", linewidth=2.5)
ax.plot(x, hard_swish(x), label="Hard-Swish", linewidth=2.5)
ax.axhline(0, color="black", linewidth=1)
ax.axvline(0, color="black", linewidth=1)
ax.set_title("ReLU vs Swish vs Hard-Swish")
ax.set_xlabel("x")
ax.set_ylabel("activation(x)")
ax.legend()
save(fig, "activation-comparison.png")

fig, axes = plt.subplots(1, 3, figsize=(15, 4.5), sharey=True)
plots = [
    ("ReLU", relu(x), "#1f77b4"),
    ("Swish", swish(x), "#ff7f0e"),
    ("Hard-Swish", hard_swish(x), "#2ca02c"),
]
for ax, (title, y, color) in zip(axes, plots):
    ax.plot(x, y, color=color, linewidth=2.5)
    ax.axhline(0, color="black", linewidth=0.8)
    ax.axvline(0, color="black", linewidth=0.8)
    ax.set_title(title)
    ax.set_xlabel("x")
axes[0].set_ylabel("activation(x)")
fig.suptitle("Three Activation Functions Viewed Separately", y=1.02)
fig.tight_layout()
save(fig, "activation-separate.png")

fig, ax = plt.subplots(figsize=(10, 6))
ax.plot(x, relu_grad(x), label="ReLU grad", linewidth=2.5)
ax.plot(x, swish_grad(x), label="Swish grad", linewidth=2.5)
ax.plot(x, hard_swish_grad(x), label="Hard-Swish grad", linewidth=2.5)
ax.axhline(0, color="black", linewidth=1)
ax.axvline(0, color="black", linewidth=1)
ax.set_title("Derivative Comparison")
ax.set_xlabel("x")
ax.set_ylabel("d activation / dx")
ax.legend()
save(fig, "derivative-comparison.png")

fig, axes = plt.subplots(1, 2, figsize=(14, 5))
axes[0].plot(x_zoom, relu(x_zoom), label="ReLU", linewidth=2.5)
axes[0].plot(x_zoom, swish(x_zoom), label="Swish", linewidth=2.5)
axes[0].plot(x_zoom, hard_swish(x_zoom), label="Hard-Swish", linewidth=2.5)
axes[0].axhline(0, color="black", linewidth=0.8)
axes[0].axvline(0, color="black", linewidth=0.8)
axes[0].set_title("Function Zoom Near x = 0")
axes[0].set_xlabel("x")
axes[0].set_ylabel("activation(x)")
axes[0].legend()

axes[1].plot(x_zoom, relu_grad(x_zoom), label="ReLU grad", linewidth=2.5)
axes[1].plot(x_zoom, swish_grad(x_zoom), label="Swish grad", linewidth=2.5)
axes[1].plot(x_zoom, hard_swish_grad(x_zoom), label="Hard-Swish grad", linewidth=2.5)
axes[1].axhline(0, color="black", linewidth=0.8)
axes[1].axvline(0, color="black", linewidth=0.8)
axes[1].set_title("Derivative Zoom Near x = 0")
axes[1].set_xlabel("x")
axes[1].set_ylabel("gradient")
axes[1].legend()
fig.tight_layout()
save(fig, "zoom-near-zero.png")

pre_alive = 1.0 * x_demo + 0.5
pre_dying = 1.0 * x_demo - 3.0
post_alive = relu(pre_alive)
post_dying = relu(pre_dying)

fig, axes = plt.subplots(1, 2, figsize=(14, 5), sharey=True)
axes[0].plot(x_demo, pre_alive, label="pre-activation", linewidth=2)
axes[0].plot(x_demo, post_alive, label="after ReLU", linewidth=2.5)
axes[0].axhline(0, color="black", linewidth=0.8)
axes[0].axvline(0, color="black", linewidth=0.8)
axes[0].set_title("A Healthy ReLU Neuron")
axes[0].set_xlabel("input")
axes[0].set_ylabel("output")
axes[0].legend()

axes[1].plot(x_demo, pre_dying, label="pre-activation", linewidth=2)
axes[1].plot(x_demo, post_dying, label="after ReLU", linewidth=2.5)
axes[1].axhline(0, color="black", linewidth=0.8)
axes[1].axvline(0, color="black", linewidth=0.8)
axes[1].set_title("A Dying ReLU Neuron")
axes[1].set_xlabel("input")
axes[1].legend()
fig.tight_layout()
save(fig, "dying-relu-demo.png")
