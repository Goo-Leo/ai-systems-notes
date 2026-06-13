from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np


plt.style.use("seaborn-v0_8-whitegrid")

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "images" / "other-convolutions"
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


# Conv1D on sequence.
fig, ax = plt.subplots(figsize=(10, 2.8))
ax.set_xlim(0, 12)
ax.set_ylim(0, 2)
ax.axis("off")
for i in range(12):
    rect = plt.Rectangle((i, 0.75), 0.8, 0.45, facecolor="#e8eef7", edgecolor="#345")
    ax.add_patch(rect)
    ax.text(i + 0.4, 0.975, str(i), ha="center", va="center", fontsize=9)
for i in [4, 5, 6]:
    rect = plt.Rectangle((i, 0.75), 0.8, 0.45, facecolor="#fdae6b", edgecolor="#333", linewidth=1.4)
    ax.add_patch(rect)
ax.annotate("kernel size = 3", xy=(5.2, 1.4), ha="center", fontsize=11)
ax.set_title("Conv1D Slides Along One Sequence Dimension")
save(fig, "conv1d-sequence-window.png")


# Conv3D conceptual slices.
fig, axes = plt.subplots(1, 3, figsize=(10, 3.8))
for idx, ax in enumerate(axes):
    draw_grid(
        ax,
        5,
        5,
        active=[(r, c) for r in range(1, 4) for c in range(1, 4)],
        title=f"depth slice {idx}",
        color="#bcbddc" if idx != 1 else "#9e9ac8",
    )
fig.suptitle("Conv3D Uses a Window Across Depth, Height, and Width", y=1.02)
fig.tight_layout()
save(fig, "conv3d-volume-window.png")


# Group convolution channel partition.
fig, ax = plt.subplots(figsize=(10, 4))
ax.axis("off")
groups = [("#9ecae1", "group 1"), ("#a1d99b", "group 2"), ("#fdae6b", "group 3"), ("#bcbddc", "group 4")]
for i, (color, label) in enumerate(groups):
    y = 0.72 - i * 0.16
    ax.add_patch(plt.Rectangle((0.08, y), 0.28, 0.10, facecolor=color, edgecolor="#333"))
    ax.add_patch(plt.Rectangle((0.64, y), 0.28, 0.10, facecolor=color, edgecolor="#333"))
    ax.text(0.22, y + 0.05, f"input {label}", ha="center", va="center", fontsize=10)
    ax.text(0.78, y + 0.05, f"output {label}", ha="center", va="center", fontsize=10)
    ax.annotate("", xy=(0.63, y + 0.05), xytext=(0.37, y + 0.05), arrowprops=dict(arrowstyle="->", lw=1.6))
ax.text(0.50, 0.88, "Grouped Conv: channels are split into independent groups", ha="center", fontsize=12)
save(fig, "group-conv-channel-groups.png")


# Spatial separable convolution.
fig, ax = plt.subplots(figsize=(10, 3.8))
ax.axis("off")
boxes = [
    (0.06, "Input"),
    (0.31, "1xK Conv\nhorizontal"),
    (0.56, "Kx1 Conv\nvertical"),
    (0.80, "Output"),
]
for x0, text in boxes:
    ax.add_patch(plt.Rectangle((x0, 0.30), 0.15, 0.38, facecolor="#f0f0f0", edgecolor="#333", linewidth=1.4))
    ax.text(x0 + 0.075, 0.49, text, ha="center", va="center", fontsize=10)
for start, end in [(0.22, 0.30), (0.47, 0.55), (0.72, 0.79)]:
    ax.annotate("", xy=(end, 0.49), xytext=(start, 0.49), arrowprops=dict(arrowstyle="->", lw=1.8))
ax.set_title("Spatially Separable Convolution")
save(fig, "spatial-separable-conv.png")


# Causal convolution mask.
fig, ax = plt.subplots(figsize=(10, 3))
ax.set_xlim(0, 12)
ax.set_ylim(0, 2)
ax.axis("off")
for i in range(12):
    color = "#a1d99b" if i <= 6 else "#f0f0f0"
    ax.add_patch(plt.Rectangle((i, 0.75), 0.8, 0.45, facecolor=color, edgecolor="#333"))
    ax.text(i + 0.4, 0.975, str(i), ha="center", va="center", fontsize=9)
ax.axvline(6.85, ymin=0.25, ymax=0.85, color="#de2d26", linewidth=2)
ax.text(6.4, 1.45, "current step", ha="center", fontsize=11)
ax.text(9.5, 1.45, "future blocked", ha="center", fontsize=11, color="#de2d26")
ax.set_title("Causal Conv Only Uses Current and Past Positions")
save(fig, "causal-conv-mask.png")


# Deformable convolution offsets.
fig, ax = plt.subplots(figsize=(5.5, 5.5))
draw_grid(ax, 7, 7, active=[], title="Deformable Conv Samples Offset Locations")
base = np.array([(2, 2), (2, 3), (2, 4), (3, 2), (3, 3), (3, 4), (4, 2), (4, 3), (4, 4)], dtype=float)
offsets = np.array([[-0.3, 0.1], [0.1, -0.2], [0.4, 0.2], [-0.2, -0.3], [0.0, 0.0], [0.3, -0.1], [-0.4, 0.25], [0.2, 0.3], [0.45, -0.25]])
for (r, c), (dr, dc) in zip(base, offsets):
    ax.plot(c + 0.5, r + 0.5, "o", color="#3182bd")
    ax.arrow(c + 0.5, r + 0.5, dc, dr, head_width=0.08, color="#de2d26", length_includes_head=True)
    ax.plot(c + 0.5 + dc, r + 0.5 + dr, "o", color="#de2d26")
save(fig, "deformable-conv-offsets.png")


# im2col.
fig, ax = plt.subplots(figsize=(11, 4))
ax.axis("off")
boxes = [
    (0.04, "Input feature map"),
    (0.31, "im2col\nextract patches"),
    (0.58, "Matrix multiply\nGEMM"),
    (0.82, "Output feature map"),
]
for x0, text in boxes:
    ax.add_patch(plt.Rectangle((x0, 0.30), 0.16, 0.40, facecolor="#e8eef7", edgecolor="#345", linewidth=1.4))
    ax.text(x0 + 0.08, 0.50, text, ha="center", va="center", fontsize=10)
for start, end in [(0.21, 0.30), (0.48, 0.57), (0.75, 0.81)]:
    ax.annotate("", xy=(end, 0.50), xytext=(start, 0.50), arrowprops=dict(arrowstyle="->", lw=1.8))
ax.set_title("im2col Converts Convolution into Matrix Multiplication")
save(fig, "im2col-flow.png")
