from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np


plt.style.use("seaborn-v0_8-whitegrid")

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "images" / "attention-operators"
OUT.mkdir(parents=True, exist_ok=True)


def save(fig, name):
    fig.savefig(OUT / name, dpi=180, bbox_inches="tight")
    plt.close(fig)


def softmax(x, axis=-1):
    shifted = x - np.max(x, axis=axis, keepdims=True)
    exp = np.exp(shifted)
    return exp / np.sum(exp, axis=axis, keepdims=True)


rng = np.random.default_rng(13)
seq_len = 6
d_model = 8
d_head = 4
heads = 3


# QKV projection flow.
fig, ax = plt.subplots(figsize=(11, 4))
ax.axis("off")
boxes = [
    (0.04, "Input X\n[T, d_model]"),
    (0.28, "Linear projections\nWq, Wk, Wv"),
    (0.54, "Q, K, V\n[T, d_head]"),
    (0.78, "Attention\ncontext vectors"),
]
for x0, text in boxes:
    ax.add_patch(plt.Rectangle((x0, 0.30), 0.18, 0.40, facecolor="#e8eef7", edgecolor="#345", linewidth=1.4))
    ax.text(x0 + 0.09, 0.50, text, ha="center", va="center", fontsize=10)
for start, end in [(0.23, 0.27), (0.47, 0.53), (0.73, 0.77)]:
    ax.annotate("", xy=(end, 0.50), xytext=(start, 0.50), arrowprops=dict(arrowstyle="->", lw=1.8))
ax.set_title("QKV Projection Flow")
save(fig, "qkv-projection-flow.png")


# Attention score matrix.
Q = rng.normal(size=(seq_len, d_head))
K = rng.normal(size=(seq_len, d_head))
scores = Q @ K.T / np.sqrt(d_head)
weights = softmax(scores, axis=-1)

fig, axes = plt.subplots(1, 2, figsize=(11, 4.5))
im0 = axes[0].imshow(scores, cmap="coolwarm", aspect="equal")
axes[0].set_title("Attention Scores\nQK^T / sqrt(d)")
axes[0].set_xlabel("key position")
axes[0].set_ylabel("query position")
fig.colorbar(im0, ax=axes[0], fraction=0.046, pad=0.04)

im1 = axes[1].imshow(weights, cmap="viridis", aspect="equal", vmin=0, vmax=1)
axes[1].set_title("Attention Weights\nsoftmax(scores)")
axes[1].set_xlabel("key position")
axes[1].set_ylabel("query position")
fig.colorbar(im1, ax=axes[1], fraction=0.046, pad=0.04)
fig.tight_layout()
save(fig, "scores-to-weights.png")


# Context computation.
V = rng.normal(size=(seq_len, d_head))
context = weights @ V

fig, axes = plt.subplots(1, 3, figsize=(13, 4))
items = [
    ("Attention Weights\n[T, T]", weights),
    ("Values V\n[T, d_head]", V),
    ("Context\n[T, d_head]", context),
]
for ax, (title, matrix) in zip(axes, items):
    im = ax.imshow(matrix, cmap="magma", aspect="auto")
    ax.set_title(title)
    ax.set_xticks(range(matrix.shape[1]))
    ax.set_yticks(range(matrix.shape[0]))
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
fig.tight_layout()
save(fig, "attention-weighted-sum.png")


# Causal mask.
mask = np.triu(np.ones((seq_len, seq_len)), k=1)
masked_scores = scores.copy()
masked_scores[mask == 1] = -8
masked_weights = softmax(masked_scores, axis=-1)

fig, axes = plt.subplots(1, 3, figsize=(13, 4))
items = [
    ("Causal Mask\nfuture positions blocked", mask),
    ("Masked Scores", masked_scores),
    ("Causal Attention Weights", masked_weights),
]
cmaps = ["Greys", "coolwarm", "viridis"]
for ax, (title, matrix), cmap in zip(axes, items, cmaps):
    im = ax.imshow(matrix, cmap=cmap, aspect="equal")
    ax.set_title(title)
    ax.set_xlabel("key position")
    ax.set_ylabel("query position")
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
fig.tight_layout()
save(fig, "causal-mask.png")


# Multi-head attention.
fig, ax = plt.subplots(figsize=(11, 4.2))
ax.axis("off")
for h in range(heads):
    y = 0.68 - h * 0.20
    ax.add_patch(plt.Rectangle((0.08, y), 0.16, 0.12, facecolor="#e8eef7", edgecolor="#345"))
    ax.text(0.16, y + 0.06, f"head {h + 1}", ha="center", va="center", fontsize=10)
    ax.add_patch(plt.Rectangle((0.38, y), 0.18, 0.12, facecolor="#fdae6b", edgecolor="#333"))
    ax.text(0.47, y + 0.06, "attention", ha="center", va="center", fontsize=10)
    ax.add_patch(plt.Rectangle((0.70, y), 0.16, 0.12, facecolor="#a1d99b", edgecolor="#333"))
    ax.text(0.78, y + 0.06, "context", ha="center", va="center", fontsize=10)
    ax.annotate("", xy=(0.37, y + 0.06), xytext=(0.25, y + 0.06), arrowprops=dict(arrowstyle="->", lw=1.5))
    ax.annotate("", xy=(0.69, y + 0.06), xytext=(0.57, y + 0.06), arrowprops=dict(arrowstyle="->", lw=1.5))
ax.add_patch(plt.Rectangle((0.88, 0.28), 0.08, 0.52, facecolor="#bcbddc", edgecolor="#333"))
ax.text(0.92, 0.54, "concat\n+ output\nprojection", ha="center", va="center", fontsize=9)
for y in [0.74, 0.54, 0.34]:
    ax.annotate("", xy=(0.88, 0.54), xytext=(0.87, y), arrowprops=dict(arrowstyle="->", lw=1.2))
ax.set_title("Multi-Head Attention Runs Several Attention Heads in Parallel")
save(fig, "multi-head-attention-flow.png")


# Scaling effect.
raw_logits = rng.normal(size=(1000, 64)) @ rng.normal(size=(64, 1))
scaled_logits = raw_logits / np.sqrt(64)
fig, axes = plt.subplots(1, 2, figsize=(11, 4))
axes[0].hist(raw_logits.ravel(), bins=40, color="#fdae6b", edgecolor="white")
axes[0].set_title("Unscaled Dot Products\nlarger variance")
axes[0].set_xlabel("logit")
axes[1].hist(scaled_logits.ravel(), bins=40, color="#9ecae1", edgecolor="white")
axes[1].set_title("Scaled by sqrt(d)\nmore controlled variance")
axes[1].set_xlabel("logit")
fig.tight_layout()
save(fig, "scaling-effect.png")


# Complexity growth.
lengths = np.arange(16, 257, 16)
quadratic = lengths**2
fig, ax = plt.subplots(figsize=(8, 5))
ax.plot(lengths, quadratic, marker="o", linewidth=2.5)
ax.set_title("Self-Attention Cost Grows Quadratically with Sequence Length")
ax.set_xlabel("sequence length")
ax.set_ylabel("relative score matrix size T x T")
save(fig, "quadratic-cost.png")
