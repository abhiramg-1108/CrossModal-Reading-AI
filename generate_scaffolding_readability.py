import os
import matplotlib.pyplot as plt
import numpy as np

os.makedirs("results", exist_ok=True)

# Academic styling
plt.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["DejaVu Sans", "Arial"],
    "axes.edgecolor": "#cccccc",
    "axes.linewidth": 0.9,
})

fig, (ax1, ax2) = plt.subplots(
    1, 2, figsize=(11.5, 4.6), gridspec_kw={"width_ratios": [1.55, 1]}
)
fig.patch.set_facecolor("white")

# ---------------------------------------------------------
# Panel A: Flesch-Kincaid Grade Level (Lower = Easier)
# ---------------------------------------------------------
labels_fk = [
    "Original\n(Advanced)",
    "Generic LLM\n('Simplify')",
    "Human\n(Elementary)",
    "Ours\n(Adaptive)",
]
vals_fk = [12.35, 10.57, 9.16, 5.94]
colors_fk = ["#8c8c8c", "#d9822b", "#4a7c9b", "#2e7d32"]

bars1 = ax1.bar(labels_fk, vals_fk, color=colors_fk, width=0.56, edgecolor="#333333", linewidth=0.7)
ax1.set_title("A. Flesch-Kincaid Grade Level (Lower = Easier)", fontsize=11.5, fontweight="bold", pad=12)
ax1.set_ylabel("U.S. Grade Level", fontsize=10.5)
ax1.set_ylim(0, 14.8)
ax1.grid(axis="y", linestyle="--", alpha=0.4)
ax1.set_axisbelow(True)
ax1.spines["top"].set_visible(False)
ax1.spines["right"].set_visible(False)

# Target 6th-7th grade guardrail band
ax1.axhspan(6.0, 7.0, color="#2e7d32", alpha=0.09, label="Target Guardrail (Grade 6–7)")
ax1.legend(loc="upper right", frameon=True, fontsize=8.8)

for bar, val in zip(bars1, vals_fk):
    ax1.text(
        bar.get_x() + bar.get_width() / 2,
        val + 0.3,
        f"{val:.2f}",
        ha="center",
        va="bottom",
        fontsize=10,
        fontweight="bold",
        color="#222222",
    )

# Annotate total drop
ax1.annotate(
    "-6.41 grades\nvs. Original",
    xy=(3, 5.94),
    xytext=(2.15, 12.6),
    arrowprops=dict(arrowstyle="->", color="#2e7d32", lw=1.4, connectionstyle="arc3,rad=-0.18"),
    fontsize=9,
    fontweight="bold",
    color="#2e7d32",
    ha="center",
)

# ---------------------------------------------------------
# Panel B: Flesch Reading Ease (Higher = Easier)
# ---------------------------------------------------------
labels_ease = ["Original\n(Advanced)", "Ours\n(Adaptive)"]
vals_ease = [47.72, 70.06]
colors_ease = ["#8c8c8c", "#2e7d32"]

bars2 = ax2.bar(labels_ease, vals_ease, color=colors_ease, width=0.45, edgecolor="#333333", linewidth=0.7)
ax2.set_title("B. Flesch Reading Ease (Higher = Easier)", fontsize=11.5, fontweight="bold", pad=12)
ax2.set_ylabel("Reading Ease Score (0–100)", fontsize=10.5)
ax2.set_ylim(0, 86)
ax2.grid(axis="y", linestyle="--", alpha=0.4)
ax2.set_axisbelow(True)
ax2.spines["top"].set_visible(False)
ax2.spines["right"].set_visible(False)

for bar, val in zip(bars2, vals_ease):
    ax2.text(
        bar.get_x() + bar.get_width() / 2,
        val + 1.8,
        f"{val:.2f}",
        ha="center",
        va="bottom",
        fontsize=10,
        fontweight="bold",
        color="#222222",
    )

# Annotate gain
ax2.annotate(
    "+22.34 pts",
    xy=(1, 70.06),
    xytext=(0.35, 76.5),
    arrowprops=dict(arrowstyle="->", color="#2e7d32", lw=1.4, connectionstyle="arc3,rad=-0.15"),
    fontsize=9.5,
    fontweight="bold",
    color="#2e7d32",
    ha="center",
)

fig.suptitle(
    "Cognitive-Adaptive LLM Scaffolding vs. Baselines (OneStop Benchmark)",
    fontsize=13,
    fontweight="bold",
    y=0.99,
)

plt.tight_layout(rect=[0, 0, 1, 0.94])
out_path = os.path.join("results", "fig2_scaffolding_readability.png")
plt.savefig(out_path, dpi=300, bbox_inches="tight")
print(f"Saved Figure 2 to {out_path}")
plt.show()