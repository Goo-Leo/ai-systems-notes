from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np


plt.style.use("seaborn-v0_8-whitegrid")

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "images" / "linear-affine"
OUT.mkdir(parents=True, exist_ok=True)


def save(fig, name):
    fig.savefig(OUT / name, dpi=180, bbox_inches="tight")
    plt.close(fig)


# Linear transform: y = wx
x = np.linspace(-4, 4, 200)
fig, ax = plt.subplots(figsize=(9, 5.5))
for w in [0.5, 1.0, 2.0, -1.0]:
    ax.plot(x, w * x, linewidth=2.5, label=f"w = {w}")
ax.axhline(0, color="black", linewidth=1)
ax.axvline(0, color="black", linewidth=1)
ax.set_title("Linear Transform: y = wx")
ax.set_xlabel("x")
ax.set_ylabel("y")
ax.legend()
save(fig, "linear-transform.png")


# Affine transform: y = wx + b
fig, ax = plt.subplots(figsize=(9, 5.5))
w = 1.2
for b in [-2, 0, 2]:
    ax.plot(x, w * x + b, linewidth=2.5, label=f"b = {b}")
ax.axhline(0, color="black", linewidth=1)
ax.axvline(0, color="black", linewidth=1)
ax.set_title("Affine Transform: y = wx + b")
ax.set_xlabel("x")
ax.set_ylabel("y")
ax.legend()
save(fig, "affine-transform.png")


# Matrix multiplication shape diagram as heatmaps.
rng = np.random.default_rng(7)
batch = rng.normal(size=(4, 3))
weight = rng.normal(size=(3, 5))
output = batch @ weight

fig, axes = plt.subplots(1, 3, figsize=(13, 4))
items = [
    ("Input X\n(batch=4, in=3)", batch),
    ("Weight W\n(in=3, out=5)", weight),
    ("Output Y = XW\n(batch=4, out=5)", output),
]
for ax, (title, matrix) in zip(axes, items):
    im = ax.imshow(matrix, cmap="viridis", aspect="auto")
    ax.set_title(title)
    ax.set_xticks(range(matrix.shape[1]))
    ax.set_yticks(range(matrix.shape[0]))
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
fig.tight_layout()
save(fig, "matmul-shapes.png")


# Bias broadcasts across the batch dimension.
bias = np.array([0.5, -0.8, 0.2, 1.0, -0.3])
biased = output + bias

fig, axes = plt.subplots(1, 3, figsize=(13, 4))
items = [
    ("Linear Output\nXW", output),
    ("Bias b\nbroadcast to each row", np.tile(bias, (4, 1))),
    ("Affine Output\nXW + b", biased),
]
for ax, (title, matrix) in zip(axes, items):
    im = ax.imshow(matrix, cmap="coolwarm", aspect="auto")
    ax.set_title(title)
    ax.set_xticks(range(matrix.shape[1]))
    ax.set_yticks(range(matrix.shape[0]))
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
fig.tight_layout()
save(fig, "bias-broadcast.png")


# Embedding lookup: token ids select rows from a table.
embedding_table = rng.normal(size=(8, 4))
token_ids = np.array([1, 5, 2, 5, 7])
selected = embedding_table[token_ids]

fig, axes = plt.subplots(1, 2, figsize=(11, 4.5))
im0 = axes[0].imshow(embedding_table, cmap="magma", aspect="auto")
axes[0].set_title("Embedding Table\n(vocab=8, dim=4)")
axes[0].set_xlabel("embedding dim")
axes[0].set_ylabel("token id")
axes[0].set_yticks(range(8))
fig.colorbar(im0, ax=axes[0], fraction=0.046, pad=0.04)

im1 = axes[1].imshow(selected, cmap="magma", aspect="auto")
axes[1].set_title("Lookup Result\nids = [1, 5, 2, 5, 7]")
axes[1].set_xlabel("embedding dim")
axes[1].set_ylabel("sequence position")
axes[1].set_yticks(range(len(token_ids)))
axes[1].set_yticklabels(token_ids)
fig.colorbar(im1, ax=axes[1], fraction=0.046, pad=0.04)
fig.tight_layout()
save(fig, "embedding-lookup.png")


# Dense layer as a shape flow.
fig, ax = plt.subplots(figsize=(10, 3))
ax.axis("off")
boxes = [
    (0.05, "X\n[batch, in_features]"),
    (0.37, "W\n[in_features, out_features]"),
    (0.68, "Y = XW + b\n[batch, out_features]"),
]
for x0, text in boxes:
    rect = plt.Rectangle((x0, 0.32), 0.24, 0.36, fill=True, color="#e8eef7", ec="#345", lw=1.5)
    ax.add_patch(rect)
    ax.text(x0 + 0.12, 0.5, text, ha="center", va="center", fontsize=11)
ax.annotate("", xy=(0.35, 0.5), xytext=(0.30, 0.5), arrowprops=dict(arrowstyle="->", lw=1.8))
ax.annotate("", xy=(0.66, 0.5), xytext=(0.61, 0.5), arrowprops=dict(arrowstyle="->", lw=1.8))
ax.set_title("Dense / Linear Layer Shape Flow")
save(fig, "dense-shape-flow.png")
