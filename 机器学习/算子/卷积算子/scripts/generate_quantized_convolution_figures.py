from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np


plt.style.use("seaborn-v0_8-whitegrid")

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "images" / "quantized-convolution"
OUT.mkdir(parents=True, exist_ok=True)


def save(fig, name):
    fig.savefig(OUT / name, dpi=180, bbox_inches="tight")
    plt.close(fig)


# Symmetric vs asymmetric quantization mapping.
x = np.linspace(-3, 3, 600)
q_sym = np.clip(np.round(x / 0.5), -6, 6)
q_asym = np.clip(np.round(x / 0.45 + 7), 0, 14)

fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
axes[0].step(x, q_sym, where="mid", linewidth=2.2)
axes[0].axvline(0, color="black", linewidth=1)
axes[0].axhline(0, color="black", linewidth=1)
axes[0].set_title("Symmetric Quantization\nzero maps to integer 0")
axes[0].set_xlabel("real value")
axes[0].set_ylabel("quantized integer")

axes[1].step(x, q_asym, where="mid", linewidth=2.2, color="#d95f0e")
axes[1].axvline(0, color="black", linewidth=1)
axes[1].axhline(7, color="black", linewidth=1)
axes[1].set_title("Asymmetric Quantization\nzero maps to zero-point")
axes[1].set_xlabel("real value")
axes[1].set_ylabel("quantized integer")
fig.tight_layout()
save(fig, "symmetric-vs-asymmetric.png")


# Per-tensor vs per-channel scale.
rng = np.random.default_rng(3)
weights = np.vstack(
    [
        rng.normal(0, 0.2, size=64),
        rng.normal(0, 0.8, size=64),
        rng.normal(0, 1.6, size=64),
        rng.normal(0, 0.4, size=64),
    ]
)

fig, axes = plt.subplots(1, 2, figsize=(12, 4.8), sharey=True)
v = np.max(np.abs(weights))
axes[0].imshow(weights, cmap="coolwarm", aspect="auto", vmin=-v, vmax=v)
axes[0].set_title("Per-tensor Scale\none scale for all output channels")
axes[0].set_xlabel("weight index")
axes[0].set_ylabel("output channel")
for i, row in enumerate(weights):
    vmax = np.max(np.abs(row))
    axes[1].imshow(row.reshape(1, -1), cmap="coolwarm", aspect="auto", vmin=-vmax, vmax=vmax, extent=[0, 64, i + 1, i])
axes[1].set_title("Per-channel Scale\none scale per output channel")
axes[1].set_xlabel("weight index")
axes[1].set_yticks(range(4))
fig.tight_layout()
save(fig, "per-tensor-vs-per-channel.png")


# Quantized convolution flow.
fig, ax = plt.subplots(figsize=(12, 4))
ax.axis("off")
boxes = [
    (0.03, "FP32\nactivation"),
    (0.23, "Quantize\nscale, zero-point"),
    (0.45, "INT8 Conv\ninteger MAC"),
    (0.67, "Requantize\nnew scale"),
    (0.86, "INT8 or FP32\noutput"),
]
for x0, text in boxes:
    rect = plt.Rectangle((x0, 0.30), 0.14, 0.40, facecolor="#e8eef7", edgecolor="#345", linewidth=1.4)
    ax.add_patch(rect)
    ax.text(x0 + 0.07, 0.50, text, ha="center", va="center", fontsize=10)
for start, end in [(0.18, 0.22), (0.38, 0.44), (0.60, 0.66), (0.82, 0.85)]:
    ax.annotate("", xy=(end, 0.50), xytext=(start, 0.50), arrowprops=dict(arrowstyle="->", lw=1.8))
ax.set_title("Typical Quantized Convolution Pipeline")
save(fig, "quantized-conv-flow.png")


# Zero-point overhead concept.
labels = ["symmetric\nweights", "asymmetric\nactivation", "asymmetric\nweights"]
overhead = [1, 2, 4]
fig, ax = plt.subplots(figsize=(8, 5))
ax.bar(labels, overhead, color=["#74c476", "#fd8d3c", "#de2d26"])
ax.set_title("Relative Kernel Complexity from Zero-points")
ax.set_ylabel("conceptual overhead")
ax.set_ylim(0, 5)
save(fig, "zero-point-overhead.png")
