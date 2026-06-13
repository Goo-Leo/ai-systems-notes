from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np


plt.style.use("seaborn-v0_8-whitegrid")

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "images" / "convolution-variants"
OUT.mkdir(parents=True, exist_ok=True)


def save(fig, name):
    fig.savefig(OUT / name, dpi=180, bbox_inches="tight")
    plt.close(fig)


def draw_grid(ax, h, w, active=None, title="", color="#9ecae1"):
    active = active or []
    ax.set_xlim(0, w)
    ax.set_ylim(0, h)
    ax.set_aspect("equal")
    ax.invert_yaxis()
    ax.set_xticks(range(w + 1))
    ax.set_yticks(range(h + 1))
    ax.grid(color="#999", linewidth=1)
    ax.tick_params(left=False, bottom=False, labelleft=False, labelbottom=False)
    for r, c in active:
        rect = plt.Rectangle((c, r), 1, 1, facecolor=color, edgecolor="#333", linewidth=1.2)
        ax.add_patch(rect)
    ax.set_title(title)


# Standard 3x3 convolution.
fig, ax = plt.subplots(figsize=(5, 5))
draw_grid(
    ax,
    7,
    7,
    active=[(r, c) for r in range(2, 5) for c in range(2, 5)],
    title="Standard 3x3 Convolution Window",
)
save(fig, "standard-conv-window.png")


# Dilated convolution.
fig, axes = plt.subplots(1, 2, figsize=(10, 5))
draw_grid(
    axes[0],
    7,
    7,
    active=[(r, c) for r in range(2, 5) for c in range(2, 5)],
    title="3x3 Conv\nDilation = 1",
)
draw_grid(
    axes[1],
    7,
    7,
    active=[(1, 1), (1, 3), (1, 5), (3, 1), (3, 3), (3, 5), (5, 1), (5, 3), (5, 5)],
    title="3x3 Conv\nDilation = 2",
    color="#fdae6b",
)
fig.tight_layout()
save(fig, "dilated-conv-receptive-field.png")


# Stride effect.
fig, axes = plt.subplots(1, 2, figsize=(10, 5))
draw_grid(
    axes[0],
    8,
    8,
    active=[(r, c) for r in range(0, 8, 1) for c in range(0, 8, 1) if r % 2 == 0 and c % 2 == 0],
    title="Stride = 1\nmore output positions",
    color="#a1d99b",
)
draw_grid(
    axes[1],
    8,
    8,
    active=[(r, c) for r in range(0, 8, 2) for c in range(0, 8, 2)],
    title="Stride = 2\nfewer output positions",
    color="#74c476",
)
fig.tight_layout()
save(fig, "stride-downsample.png")


# 1x1 convolution channel mixing.
fig, ax = plt.subplots(figsize=(9, 4))
ax.axis("off")
boxes = [
    (0.06, "Input pixel\nC_in channels"),
    (0.39, "1x1 Conv\nchannel mixing"),
    (0.72, "Output pixel\nC_out channels"),
]
for x0, text in boxes:
    rect = plt.Rectangle((x0, 0.32), 0.22, 0.34, facecolor="#e8eef7", edgecolor="#345", linewidth=1.5)
    ax.add_patch(rect)
    ax.text(x0 + 0.11, 0.49, text, ha="center", va="center", fontsize=11)
ax.annotate("", xy=(0.36, 0.49), xytext=(0.29, 0.49), arrowprops=dict(arrowstyle="->", lw=1.8))
ax.annotate("", xy=(0.69, 0.49), xytext=(0.62, 0.49), arrowprops=dict(arrowstyle="->", lw=1.8))
ax.set_title("1x1 Convolution Mixes Channels at Each Spatial Location")
save(fig, "pointwise-conv-channel-mixing.png")


# Depthwise separable convolution flow.
fig, ax = plt.subplots(figsize=(11, 4))
ax.axis("off")
boxes = [
    (0.03, "Input\nH x W x C"),
    (0.28, "Depthwise 3x3\nspatial filtering\nper channel"),
    (0.55, "Pointwise 1x1\nchannel mixing"),
    (0.80, "Output\nH x W x C_out"),
]
for x0, text in boxes:
    rect = plt.Rectangle((x0, 0.26), 0.18, 0.48, facecolor="#f0f0f0", edgecolor="#333", linewidth=1.4)
    ax.add_patch(rect)
    ax.text(x0 + 0.09, 0.50, text, ha="center", va="center", fontsize=10)
for start, end in [(0.22, 0.27), (0.47, 0.54), (0.74, 0.79)]:
    ax.annotate("", xy=(end, 0.50), xytext=(start, 0.50), arrowprops=dict(arrowstyle="->", lw=1.8))
ax.set_title("Depthwise Separable Convolution")
save(fig, "depthwise-separable-flow.png")


# Transposed convolution intuition.
fig, axes = plt.subplots(1, 2, figsize=(10, 4.5))
draw_grid(
    axes[0],
    4,
    4,
    active=[(1, 1), (1, 2), (2, 1), (2, 2)],
    title="Low-resolution feature map",
    color="#bcbddc",
)
draw_grid(
    axes[1],
    8,
    8,
    active=[(2, 2), (2, 3), (3, 2), (3, 3), (4, 4), (4, 5), (5, 4), (5, 5)],
    title="Transposed Conv\nlearned upsampling",
    color="#9e9ac8",
)
fig.tight_layout()
save(fig, "transposed-conv-upsampling.png")
