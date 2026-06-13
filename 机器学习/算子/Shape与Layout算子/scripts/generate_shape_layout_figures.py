from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np


plt.style.use("seaborn-v0_8-whitegrid")

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "images" / "shape-layout"
OUT.mkdir(parents=True, exist_ok=True)


def save(fig, name):
    fig.savefig(OUT / name, dpi=180, bbox_inches="tight")
    plt.close(fig)


def draw_matrix_grid(ax, matrix, origin, title, cmap_name="viridis"):
    x0, y0 = origin
    rows, cols = matrix.shape
    cmap = plt.get_cmap(cmap_name)
    norm = plt.Normalize(vmin=matrix.min(), vmax=matrix.max())
    for r in range(rows):
        for c in range(cols):
            value = matrix[r, c]
            rect = plt.Rectangle((x0 + c, y0 + rows - 1 - r), 1, 1, facecolor=cmap(norm(value)), edgecolor="#333")
            ax.add_patch(rect)
            ax.text(x0 + c + 0.5, y0 + rows - 1 - r + 0.5, str(value), ha="center", va="center", color="white", fontsize=9)
    ax.text(x0 + cols / 2, y0 + rows + 0.35, title, ha="center", va="bottom", fontsize=12)


# Reshape keeps element count.
fig, ax = plt.subplots(figsize=(11, 3.8))
ax.axis("off")
boxes = [
    (0.05, "Original tensor\n[2, 3, 4]\n24 elements"),
    (0.38, "Reshape"),
    (0.68, "New tensor\n[6, 4]\n24 elements"),
]
for x0, text in boxes:
    ax.add_patch(plt.Rectangle((x0, 0.28), 0.20, 0.42, facecolor="#e8eef7", edgecolor="#345", linewidth=1.4))
    ax.text(x0 + 0.10, 0.49, text, ha="center", va="center", fontsize=11)
for start, end in [(0.26, 0.37), (0.59, 0.67)]:
    ax.annotate("", xy=(end, 0.49), xytext=(start, 0.49), arrowprops=dict(arrowstyle="->", lw=1.8))
ax.set_title("Reshape Changes Shape but Preserves Number of Elements")
save(fig, "reshape-preserve-elements.png")


# Flatten shape flow.
fig, ax = plt.subplots(figsize=(10, 3.5))
ax.axis("off")
boxes = [
    (0.07, "Feature map\n[N, C, H, W]"),
    (0.40, "Flatten\nfrom dim=1"),
    (0.70, "Vector\n[N, C*H*W]"),
]
for x0, text in boxes:
    ax.add_patch(plt.Rectangle((x0, 0.30), 0.20, 0.40, facecolor="#f0f0f0", edgecolor="#333", linewidth=1.4))
    ax.text(x0 + 0.10, 0.50, text, ha="center", va="center", fontsize=11)
for start, end in [(0.28, 0.39), (0.61, 0.69)]:
    ax.annotate("", xy=(end, 0.50), xytext=(start, 0.50), arrowprops=dict(arrowstyle="->", lw=1.8))
ax.set_title("Flatten Often Bridges CNN Features to Linear Layers")
save(fig, "flatten-flow.png")


# Squeeze / unsqueeze.
fig, ax = plt.subplots(figsize=(11, 3.6))
ax.axis("off")
boxes = [
    (0.04, "Tensor\n[1, 3, 1, 224, 224]"),
    (0.31, "Squeeze\nremove size-1 dims"),
    (0.58, "Tensor\n[3, 224, 224]"),
    (0.80, "Unsqueeze\nadd size-1 dim"),
]
for x0, text in boxes:
    ax.add_patch(plt.Rectangle((x0, 0.30), 0.17, 0.40, facecolor="#e8eef7", edgecolor="#345", linewidth=1.4))
    ax.text(x0 + 0.085, 0.50, text, ha="center", va="center", fontsize=10)
for start, end in [(0.22, 0.30), (0.49, 0.57), (0.76, 0.79)]:
    ax.annotate("", xy=(end, 0.50), xytext=(start, 0.50), arrowprops=dict(arrowstyle="->", lw=1.8))
ax.set_title("Squeeze and Unsqueeze Only Change Singleton Dimensions")
save(fig, "squeeze-unsqueeze.png")


# Transpose / permute axes.
data = np.arange(12).reshape(3, 4)
transposed = data.T
fig, ax = plt.subplots(figsize=(10, 5))
ax.set_aspect("equal")
ax.axis("off")
draw_matrix_grid(ax, data, origin=(0, 0), title="Original [3, 4]", cmap_name="viridis")
draw_matrix_grid(ax, transposed, origin=(6, 0), title="Transposed [4, 3]", cmap_name="viridis")
ax.annotate("", xy=(5.35, 2.0), xytext=(4.65, 2.0), arrowprops=dict(arrowstyle="->", lw=1.8))
ax.set_xlim(-0.2, 9.4)
ax.set_ylim(-0.2, 4.8)
save(fig, "transpose-matrix.png")


# NCHW vs NHWC.
fig, axes = plt.subplots(1, 2, figsize=(12, 4))
axes[0].axis("off")
axes[1].axis("off")
layouts = [
    (axes[0], "NCHW\n[N, C, H, W]", ["N", "C", "H", "W"], ["#9ecae1", "#fdae6b", "#a1d99b", "#bcbddc"]),
    (axes[1], "NHWC\n[N, H, W, C]", ["N", "H", "W", "C"], ["#9ecae1", "#a1d99b", "#bcbddc", "#fdae6b"]),
]
for ax, title, labels, colors in layouts:
    for i, (label, color) in enumerate(zip(labels, colors)):
        ax.add_patch(plt.Rectangle((0.12 + i * 0.18, 0.42), 0.14, 0.22, facecolor=color, edgecolor="#333"))
        ax.text(0.19 + i * 0.18, 0.53, label, ha="center", va="center", fontsize=12)
    ax.set_title(title)
save(fig, "nchw-vs-nhwc.png")


# Layout conversion cost.
fig, ax = plt.subplots(figsize=(10, 4))
ax.axis("off")
boxes = [
    (0.05, "Conv kernel\nexpects NCHW"),
    (0.33, "Transpose\nNCHW -> NHWC"),
    (0.61, "Next kernel\nexpects NHWC"),
    (0.82, "Extra memory\nmovement"),
]
for x0, text in boxes:
    ax.add_patch(plt.Rectangle((x0, 0.30), 0.16, 0.40, facecolor="#f0f0f0", edgecolor="#333", linewidth=1.4))
    ax.text(x0 + 0.08, 0.50, text, ha="center", va="center", fontsize=10)
for start, end in [(0.22, 0.32), (0.50, 0.60), (0.78, 0.81)]:
    ax.annotate("", xy=(end, 0.50), xytext=(start, 0.50), arrowprops=dict(arrowstyle="->", lw=1.8))
ax.set_title("Layout Conversion Can Add Real Runtime Cost")
save(fig, "layout-conversion-cost.png")


# Contiguous memory intuition.
fig, ax = plt.subplots(figsize=(11, 5))
ax.set_aspect("equal")
ax.axis("off")
draw_matrix_grid(ax, np.arange(12).reshape(3, 4), origin=(0, 0), title="Contiguous Row-major Access", cmap_name="magma")
draw_matrix_grid(ax, np.arange(12).reshape(3, 4).T, origin=(6, 0), title="Transposed View\nstrided access", cmap_name="magma")
ax.annotate("", xy=(5.35, 2.0), xytext=(4.65, 2.0), arrowprops=dict(arrowstyle="->", lw=1.8))
ax.set_xlim(-0.2, 9.4)
ax.set_ylim(-0.2, 5.0)
save(fig, "contiguous-vs-strided.png")


# Shape op chain in inference graph.
fig, ax = plt.subplots(figsize=(12, 4))
ax.axis("off")
boxes = [
    (0.03, "Input"),
    (0.20, "Transpose"),
    (0.38, "Reshape"),
    (0.56, "Concat"),
    (0.74, "MatMul / Conv"),
    (0.90, "Output"),
]
for x0, text in boxes:
    ax.add_patch(plt.Rectangle((x0, 0.32), 0.12, 0.34, facecolor="#e8eef7", edgecolor="#345", linewidth=1.3))
    ax.text(x0 + 0.06, 0.49, text, ha="center", va="center", fontsize=10)
for start, end in [(0.16, 0.19), (0.33, 0.37), (0.51, 0.55), (0.69, 0.73), (0.87, 0.89)]:
    ax.annotate("", xy=(end, 0.49), xytext=(start, 0.49), arrowprops=dict(arrowstyle="->", lw=1.6))
ax.set_title("Shape and Layout Ops Often Surround Expensive Compute Ops")
save(fig, "shape-op-chain.png")
