from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np


plt.style.use("seaborn-v0_8-whitegrid")

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "images" / "normalization-operators"
OUT.mkdir(parents=True, exist_ok=True)


def save(fig, name):
    fig.savefig(OUT / name, dpi=180, bbox_inches="tight")
    plt.close(fig)


def draw_tensor_axes(ax, title, highlighted, shape=(4, 6)):
    ax.set_xlim(0, shape[1])
    ax.set_ylim(0, shape[0])
    ax.set_aspect("equal")
    ax.invert_yaxis()
    ax.set_xticks(range(shape[1] + 1))
    ax.set_yticks(range(shape[0] + 1))
    ax.grid(color="#999", linewidth=1)
    ax.tick_params(left=False, bottom=False, labelleft=False, labelbottom=False)
    for r, c in highlighted:
        ax.add_patch(plt.Rectangle((c, r), 1, 1, facecolor="#9ecae1", edgecolor="#333", linewidth=1.0))
    ax.set_title(title)


# Normalization effect on distributions.
rng = np.random.default_rng(11)
raw = rng.normal(loc=7.0, scale=2.5, size=2000)
normalized = (raw - raw.mean()) / raw.std()

fig, axes = plt.subplots(1, 2, figsize=(12, 4.5), sharey=True)
axes[0].hist(raw, bins=40, color="#fdae6b", edgecolor="white")
axes[0].axvline(raw.mean(), color="black", linewidth=1.5, label="mean")
axes[0].set_title("Before Normalization")
axes[0].set_xlabel("value")
axes[0].legend()

axes[1].hist(normalized, bins=40, color="#9ecae1", edgecolor="white")
axes[1].axvline(0, color="black", linewidth=1.5, label="mean = 0")
axes[1].set_title("After Normalization")
axes[1].set_xlabel("normalized value")
axes[1].legend()
fig.tight_layout()
save(fig, "normalization-distribution.png")


# BatchNorm vs LayerNorm axes on [batch, features].
fig, axes = plt.subplots(1, 2, figsize=(10, 4.5))
batchnorm_cells = [(r, 2) for r in range(4)]
layernorm_cells = [(1, c) for c in range(6)]
draw_tensor_axes(axes[0], "BatchNorm\nnormalize one feature across batch", batchnorm_cells)
draw_tensor_axes(axes[1], "LayerNorm\nnormalize one sample across features", layernorm_cells)
fig.tight_layout()
save(fig, "batchnorm-vs-layernorm-axes.png")


# CNN normalization axes.
fig, axes = plt.subplots(1, 3, figsize=(13, 4.2))
draw_tensor_axes(
    axes[0],
    "BatchNorm2D\nper channel across N,H,W",
    [(r, c) for r in range(4) for c in [2]],
)
draw_tensor_axes(
    axes[1],
    "InstanceNorm\nper sample, per channel",
    [(1, c) for c in range(6)],
)
draw_tensor_axes(
    axes[2],
    "GroupNorm\ngroups of channels",
    [(r, c) for r in range(1, 3) for c in range(1, 4)],
)
fig.tight_layout()
save(fig, "cnn-normalization-axes.png")


# GroupNorm channel grouping.
fig, ax = plt.subplots(figsize=(10, 3.5))
ax.axis("off")
colors = ["#9ecae1", "#a1d99b", "#fdae6b", "#bcbddc"]
for i in range(8):
    group = i // 2
    ax.add_patch(plt.Rectangle((0.08 + i * 0.10, 0.45), 0.08, 0.22, facecolor=colors[group], edgecolor="#333"))
    ax.text(0.12 + i * 0.10, 0.56, f"C{i}", ha="center", va="center", fontsize=9)
for group in range(4):
    ax.text(0.17 + group * 0.20, 0.28, f"group {group + 1}", ha="center", va="center", fontsize=10)
ax.set_title("GroupNorm Splits Channels into Groups")
save(fig, "groupnorm-channel-groups.png")


# RMSNorm vs LayerNorm operation.
x = np.linspace(-3, 3, 300)
sample = np.array([2.0, 1.0, -1.0, 4.0, 0.5, -0.5])
layer_normed = (sample - sample.mean()) / sample.std()
rms_normed = sample / np.sqrt(np.mean(sample**2))

fig, ax = plt.subplots(figsize=(9, 5.2))
idx = np.arange(len(sample))
width = 0.25
ax.bar(idx - width, sample, width, label="raw")
ax.bar(idx, layer_normed, width, label="LayerNorm")
ax.bar(idx + width, rms_normed, width, label="RMSNorm")
ax.axhline(0, color="black", linewidth=1)
ax.set_title("LayerNorm Centers and Scales; RMSNorm Scales Only")
ax.set_xlabel("feature index")
ax.set_ylabel("value")
ax.legend()
save(fig, "layernorm-vs-rmsnorm.png")


# Training vs inference BatchNorm flow.
fig, ax = plt.subplots(figsize=(11, 4))
ax.axis("off")
boxes = [
    (0.05, "Training\nbatch statistics"),
    (0.31, "Update running\nmean / variance"),
    (0.57, "Inference\nrunning statistics"),
    (0.80, "Stable output\nwithout batch dependency"),
]
for x0, text in boxes:
    ax.add_patch(plt.Rectangle((x0, 0.30), 0.16, 0.40, facecolor="#e8eef7", edgecolor="#345", linewidth=1.4))
    ax.text(x0 + 0.08, 0.50, text, ha="center", va="center", fontsize=10)
for start, end in [(0.22, 0.30), (0.48, 0.56), (0.74, 0.79)]:
    ax.annotate("", xy=(end, 0.50), xytext=(start, 0.50), arrowprops=dict(arrowstyle="->", lw=1.8))
ax.set_title("BatchNorm Uses Different Statistics in Training and Inference")
save(fig, "batchnorm-training-inference.png")
