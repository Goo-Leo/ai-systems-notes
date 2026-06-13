from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np


plt.style.use("seaborn-v0_8-whitegrid")

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "images" / "probability-output"
OUT.mkdir(parents=True, exist_ok=True)


def save(fig, name):
    fig.savefig(OUT / name, dpi=180, bbox_inches="tight")
    plt.close(fig)


def softmax(logits, temperature=1.0):
    z = logits / temperature
    z = z - np.max(z)
    exp = np.exp(z)
    return exp / exp.sum()


logits = np.array([2.8, 1.6, 0.7, 0.1, -0.8, -1.4])
tokens = ["A", "B", "C", "D", "E", "F"]
probs = softmax(logits)


# Logits to probabilities.
fig, axes = plt.subplots(1, 2, figsize=(11, 4.5))
axes[0].bar(tokens, logits, color="#9ecae1")
axes[0].axhline(0, color="black", linewidth=1)
axes[0].set_title("Raw Logits")
axes[0].set_ylabel("logit")
axes[1].bar(tokens, probs, color="#a1d99b")
axes[1].set_title("Softmax Probabilities")
axes[1].set_ylabel("probability")
axes[1].set_ylim(0, 1)
fig.tight_layout()
save(fig, "logits-to-softmax.png")


# Temperature effect.
temperatures = [0.5, 1.0, 2.0]
fig, axes = plt.subplots(1, 3, figsize=(13, 4), sharey=True)
for ax, temp in zip(axes, temperatures):
    p = softmax(logits, temperature=temp)
    ax.bar(tokens, p, color="#fdae6b")
    ax.set_title(f"temperature = {temp}")
    ax.set_ylim(0, 1)
    ax.set_xlabel("class / token")
axes[0].set_ylabel("probability")
fig.suptitle("Temperature Controls Probability Sharpness", y=1.02)
fig.tight_layout()
save(fig, "temperature-effect.png")


# Argmax and TopK.
topk = 3
idx = np.argsort(probs)[::-1]
top_idx = idx[:topk]
colors = ["#74c476" if i in top_idx else "#d9d9d9" for i in range(len(tokens))]

fig, axes = plt.subplots(1, 2, figsize=(11, 4.5))
axes[0].bar(tokens, probs, color=["#31a354" if i == idx[0] else "#d9d9d9" for i in range(len(tokens))])
axes[0].set_title("Argmax Selects Highest Probability")
axes[0].set_ylim(0, 1)
axes[0].set_ylabel("probability")
axes[1].bar(tokens, probs, color=colors)
axes[1].set_title("Top-k Keeps k Highest Candidates")
axes[1].set_ylim(0, 1)
fig.tight_layout()
save(fig, "argmax-topk.png")


# Top-p nucleus sampling.
sorted_probs = probs[idx]
cum = np.cumsum(sorted_probs)
p_threshold = 0.85
keep_count = np.searchsorted(cum, p_threshold) + 1
kept = idx[:keep_count]
colors = ["#756bb1" if i in kept else "#d9d9d9" for i in range(len(tokens))]

fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
axes[0].bar([tokens[i] for i in idx], sorted_probs, color="#9e9ac8")
axes[0].plot(range(len(tokens)), cum, marker="o", color="#de2d26", label="cumulative probability")
axes[0].axhline(p_threshold, color="black", linestyle="--", label=f"p = {p_threshold}")
axes[0].set_title("Sorted Probabilities and Cumulative Mass")
axes[0].set_ylim(0, 1.05)
axes[0].legend()
axes[1].bar(tokens, probs, color=colors)
axes[1].set_title("Top-p Keeps Minimal Set Above Threshold")
axes[1].set_ylim(0, 1)
fig.tight_layout()
save(fig, "top-p-sampling.png")


# LogSoftmax stability intuition.
large_logits = np.array([1002.0, 1001.0, 999.0, 995.0])
shifted = large_logits - np.max(large_logits)
fig, axes = plt.subplots(1, 2, figsize=(11, 4.5))
axes[0].bar(range(len(large_logits)), large_logits, color="#fdae6b")
axes[0].set_title("Large Logits")
axes[0].set_xlabel("class")
axes[0].set_ylabel("value")
axes[1].bar(range(len(shifted)), shifted, color="#9ecae1")
axes[1].set_title("Shift by max(logits)\nSame softmax, safer exp")
axes[1].set_xlabel("class")
axes[1].set_ylabel("shifted value")
fig.tight_layout()
save(fig, "logsumexp-stability.png")


# Sampling as multinomial draw.
rng = np.random.default_rng(23)
draws = rng.choice(len(tokens), size=5000, p=probs)
counts = np.bincount(draws, minlength=len(tokens)) / len(draws)

fig, ax = plt.subplots(figsize=(9, 5))
x = np.arange(len(tokens))
width = 0.35
ax.bar(x - width / 2, probs, width, label="target probability", color="#9ecae1")
ax.bar(x + width / 2, counts, width, label="sample frequency", color="#a1d99b")
ax.set_xticks(x)
ax.set_xticklabels(tokens)
ax.set_ylim(0, 1)
ax.set_title("Sampling Frequencies Approach the Probability Distribution")
ax.set_ylabel("probability / frequency")
ax.legend()
save(fig, "sampling-frequency.png")
