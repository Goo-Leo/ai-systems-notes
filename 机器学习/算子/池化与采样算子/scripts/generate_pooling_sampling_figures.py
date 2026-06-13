from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np


plt.style.use("seaborn-v0_8-whitegrid")

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "images" / "pooling-sampling"
OUT.mkdir(parents=True, exist_ok=True)


def save(fig, name):
    fig.savefig(OUT / name, dpi=180, bbox_inches="tight")
    plt.close(fig)


def draw_matrix(ax, data, title):
    im = ax.imshow(data, cmap="viridis", aspect="equal")
    ax.set_title(title)
    ax.set_xticks(range(data.shape[1]))
    ax.set_yticks(range(data.shape[0]))
    for i in range(data.shape[0]):
        for j in range(data.shape[1]):
            ax.text(j, i, f"{data[i, j]:.0f}", ha="center", va="center", color="white", fontsize=9)
    return im


feature = np.array(
    [
        [1, 2, 5, 4],
        [3, 8, 7, 2],
        [4, 6, 1, 3],
        [2, 9, 0, 5],
    ],
    dtype=float,
)
maxpool = np.array([[8, 7], [9, 5]], dtype=float)
avgpool = np.array([[3.5, 4.5], [5.25, 2.25]], dtype=float)

fig, axes = plt.subplots(1, 3, figsize=(12, 4))
draw_matrix(axes[0], feature, "Input Feature Map")
draw_matrix(axes[1], maxpool, "2x2 MaxPool")
draw_matrix(axes[2], avgpool, "2x2 AvgPool")
fig.tight_layout()
save(fig, "maxpool-vs-avgpool.png")


# Global average pooling.
rng = np.random.default_rng(5)
channels = rng.normal(size=(3, 5, 5))
gap = channels.mean(axis=(1, 2))

fig, axes = plt.subplots(1, 4, figsize=(13, 3.8))
for c in range(3):
    im = axes[c].imshow(channels[c], cmap="magma", aspect="equal")
    axes[c].set_title(f"channel {c}")
    axes[c].set_xticks([])
    axes[c].set_yticks([])
axes[3].bar(range(3), gap, color=["#9ecae1", "#a1d99b", "#fdae6b"])
axes[3].axhline(0, color="black", linewidth=1)
axes[3].set_title("GlobalAvgPool\none value per channel")
axes[3].set_xlabel("channel")
fig.tight_layout()
save(fig, "global-average-pooling.png")


# Upsampling comparison.
low = np.array([[1, 3], [2, 4]], dtype=float)
nearest = np.repeat(np.repeat(low, 2, axis=0), 2, axis=1)
bilinear = np.array(
    [
        [1.0, 1.67, 2.33, 3.0],
        [1.33, 2.0, 2.67, 3.33],
        [1.67, 2.33, 3.0, 3.67],
        [2.0, 2.67, 3.33, 4.0],
    ]
)

fig, axes = plt.subplots(1, 3, figsize=(12, 4))
draw_matrix(axes[0], low, "Low Resolution")
draw_matrix(axes[1], nearest, "Nearest Upsample")
draw_matrix(axes[2], bilinear, "Bilinear Interpolate")
fig.tight_layout()
save(fig, "upsample-nearest-bilinear.png")


# PixelShuffle shape flow.
fig, ax = plt.subplots(figsize=(11, 4))
ax.axis("off")
boxes = [
    (0.04, "Input\nH x W x (C*r^2)"),
    (0.34, "PixelShuffle\nrearrange channels"),
    (0.68, "Output\n(H*r) x (W*r) x C"),
]
for x0, text in boxes:
    ax.add_patch(plt.Rectangle((x0, 0.30), 0.22, 0.40, facecolor="#e8eef7", edgecolor="#345", linewidth=1.4))
    ax.text(x0 + 0.11, 0.50, text, ha="center", va="center", fontsize=11)
for start, end in [(0.27, 0.33), (0.57, 0.67)]:
    ax.annotate("", xy=(end, 0.50), xytext=(start, 0.50), arrowprops=dict(arrowstyle="->", lw=1.8))
ax.set_title("PixelShuffle Moves Channel Information into Spatial Resolution")
save(fig, "pixelshuffle-shape-flow.png")


# Downsample and upsample role.
fig, ax = plt.subplots(figsize=(11, 3.8))
ax.axis("off")
boxes = [
    (0.04, "High-res\nfeature map"),
    (0.30, "Pooling / Stride\nDownsample"),
    (0.56, "Compact\nrepresentation"),
    (0.78, "Upsample\nrestore size"),
]
for x0, text in boxes:
    ax.add_patch(plt.Rectangle((x0, 0.30), 0.17, 0.40, facecolor="#f0f0f0", edgecolor="#333", linewidth=1.4))
    ax.text(x0 + 0.085, 0.50, text, ha="center", va="center", fontsize=10)
for start, end in [(0.22, 0.29), (0.48, 0.55), (0.74, 0.77)]:
    ax.annotate("", xy=(end, 0.50), xytext=(start, 0.50), arrowprops=dict(arrowstyle="->", lw=1.8))
ax.set_title("Sampling Operators Change Spatial Resolution")
save(fig, "sampling-resolution-flow.png")
