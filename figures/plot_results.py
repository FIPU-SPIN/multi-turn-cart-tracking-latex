"""Draws the four figures of the Results section from data/numbers.json and data/cost.json."""
import json
from math import floor
from pathlib import Path
from statistics import mean

import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch, Rectangle

HERE = Path(__file__).parent
D = json.loads((HERE / "data/numbers.json").read_text())
COST = json.loads((HERE / "data/cost.json").read_text())
FEW, LORA = D["few-shot"], D["lora"]
NAMES = {
    "qwen3.5-0.8b": "Qwen 0.8B", "qwen3.5-2b": "Qwen 2B", "llama3.2-3b": "Llama 3B", "qwen3.5-4b": "Qwen 4B",
    "llama3.1-8b": "Llama 8B", "qwen3.5-9b": "Qwen 9B", "gemma4-12b": "Gemma 12B",
}
TRAINED = [m for m in NAMES if m in LORA]
SETUPS = {"A": "Whole cart", "B": "Operations from history", "C": "Operations from cart"}
BLUE, ORANGE, AQUA, YELLOW, PURPLE = "#257de0", "#f47230", "#00b894", "#f2a600", "#b04fa8"
INK, GREY, GRID = "#191919", "#555555", "#e2e2e2"
plt.rcParams.update({
    "font.family": "sans-serif", "font.size": 13, "text.color": INK, "axes.labelcolor": INK, "axes.edgecolor": "#a0a0a0",
    "xtick.color": GREY, "ytick.color": GREY, "axes.spines.top": False, "axes.spines.right": False, "axes.axisbelow": True,
})


def save(fig, name):
    fig.savefig(HERE / f"{name}.png", dpi=800, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def limits():
    """Cart accuracy by length and level, mean over the setups and the two kinds of references."""
    classes = [(95, "#0f4a96", "white", "95 or more"), (90, "#2370cd", "white", "90 to 95"), (80, "#84b9f3", INK, "80 to 90"),
               (50, "#cce3fd", INK, "50 to 80"), (0, "#f1f1f1", INK, "below 50")]
    fig, ax = plt.subplots(figsize=(9, 7.2))
    y, ticks = 0.0, []
    for title, runs in (("Few-shot", FEW), ("LoRA", LORA)):
        ax.text(-0.15, y + 0.35, title, ha="right", va="center", fontsize=14, fontweight="bold")
        if not ticks:
            for i, level in enumerate(("L1", "L2", "L3")):
                ax.text(i * 4.25 + 2, y - 0.55, level, ha="center", va="center", fontsize=14, fontweight="bold")
        for i in range(3):
            for j, n in enumerate((1, 3, 5, 10)):
                ax.text(i * 4.25 + j + 0.5, y + 0.35, str(n), ha="center", va="center", color=GREY)
        y += 0.8
        for m in (m for m in NAMES if m in runs):
            ax.text(-0.15, y + 0.5, NAMES[m], ha="right", va="center")
            for i, level in enumerate(("L1", "L2", "L3")):
                for j, n in enumerate((1, 3, 5, 10)):
                    kinds = ("explicit",) if n == 1 else ("explicit", "mixed")
                    v = 100 * mean(runs[m][s]["free"]["cells"][f"core-t{n}-{level}-{k}"] for s in SETUPS for k in kinds)
                    _, color, ink, _ = next(c for c in classes if v >= c[0])
                    x = i * 4.25 + j
                    ax.add_patch(Rectangle((x + 0.03, y + 0.04), 0.94, 0.92, color=color, lw=0))
                    ax.text(x + 0.5, y + 0.5, str(floor(v)), ha="center", va="center", color=ink, fontsize=13)
            ticks.append(y)
            y += 1
        y += 0.5
    ax.set_xlim(-2.2, 12.5)
    ax.set_ylim(y - 0.4, -1)
    ax.axis("off")
    fig.legend(handles=[Patch(color=c, label=t) for _, c, _, t in classes[::-1]], title="Correct carts (%)", loc="lower center",
               ncol=5, frameon=False, bbox_to_anchor=(0.52, 0.0), handlelength=1.3, columnspacing=1.3)
    save(fig, "accuracy_by_length_and_detail")


def by_message():
    """Cart accuracy by message in conversations of 10 messages, mean over the setups."""
    fig, axes = plt.subplots(2, 4, figsize=(9.6, 5.6), sharex=True, sharey=True)
    for ax, m in zip(axes.flat, NAMES):
        for runs, color in ((FEW, BLUE), (LORA, ORANGE)):
            if m in runs:
                for mode, style in (("free", "-"), ("gold", (0, (3, 1.5)))):
                    v = [100 * mean(p) for p in zip(*(runs[m][s][mode]["by message"] for s in SETUPS))]
                    ax.plot(range(1, 11), v, color=color, ls=style, lw=2.2)
        ax.set_title(NAMES[m], fontsize=14)
        ax.set_ylim(0, 102)
        ax.set_xticks([1, 5, 10])
        ax.set_yticks([0, 25, 50, 75, 100])
        ax.grid(axis="y", color=GRID)
    axes[0, 3].tick_params(labelbottom=True)
    axes[0, 3].set_xlabel("Message")
    for ax in axes[1, :3]:
        ax.set_xlabel("Message")
    for ax in axes[:, 0]:
        ax.set_ylabel("Cart accuracy (%)")
    axes[1, 3].axis("off")
    axes[1, 3].legend(handles=[
        Line2D([], [], color=BLUE, lw=2.2, label="Few-shot,\nown answers"),
        Line2D([], [], color=BLUE, lw=2.2, ls=(0, (3, 1.5)), label="Few-shot,\ncorrect history"),
        Line2D([], [], color=ORANGE, lw=2.2, label="LoRA,\nown answers"),
        Line2D([], [], color=ORANGE, lw=2.2, ls=(0, (3, 1.5)), label="LoRA,\ncorrect history"),
    ], loc="center", frameon=False, handlelength=2.2, labelspacing=0.8)
    fig.tight_layout()
    save(fig, "accuracy_by_message")


def cost():
    """GPU energy per message."""
    look = {"A": (BLUE, "white"), "B": (ORANGE, INK), "C": (AQUA, INK)}
    fig, axes = plt.subplots(2, 1, figsize=(9, 7.4), sharey=True)
    for ax, title, prices in ((axes[0], "Few-shot", COST["few-shot"]), (axes[1], "LoRA", COST["lora"])):
        models = [m for m in NAMES if m in prices]
        for i, m in enumerate(models):
            for k, s in enumerate(SETUPS):
                v = prices[m][s]["joules"]
                x = i + (k - 1) * 0.32
                inside = v >= 55
                ax.bar(x, v, width=0.31, color=look[s][0], edgecolor="white", linewidth=1)
                ax.text(x, v / 2 if inside else v + 5, f"{v:.0f}", ha="center", va="center" if inside else "bottom",
                        color=look[s][1] if inside else INK, fontsize=11.5)
        ax.set_xticks(range(len(models)), [NAMES[m] for m in models], color=INK)
        ax.set_xlim(-0.55, 6.55)
        ax.set_ylim(0, 400)
        ax.set_title(title, loc="left", fontsize=14)
        ax.set_ylabel("Energy per message (J)")
        ax.grid(axis="y", color=GRID)
        ax.tick_params(axis="x", length=0)
    fig.tight_layout()
    fig.legend(handles=[Patch(color=look[s][0], label=n) for s, n in SETUPS.items()], loc="upper center", ncol=3, frameon=False,
               bbox_to_anchor=(0.53, 0.02), handlelength=1.3)
    save(fig, "energy_per_message")


def mistakes():
    """Kinds of wrong carts of the trained models, share of messages, mean over the setups."""
    kinds = [("split differently", "Split\ndifferently", PURPLE, "white"), ("shortened", "Shortened\nproduct name", BLUE, "white"), ("wrong brand", "Wrong\nbrand", ORANGE, INK),
             ("written differently", "Spelled\ndifferently", AQUA, INK), ("other mistake", "Other\nmistake", YELLOW, INK)]
    fig, ax = plt.subplots(figsize=(9, 4.8))
    for y, m in enumerate(TRAINED):
        left = 0.0
        for key, _, color, ink in kinds:
            v = mean(100 * LORA[m][s]["free"]["mistakes"][key] / sum(LORA[m][s]["free"]["mistakes"].values()) for s in SETUPS)
            ax.barh(y, v, left=left, color=color, height=0.68, edgecolor="white", linewidth=1.5)
            ax.text(left + v / 2, y, f"{v:.1f}", ha="center", va="center", color=ink, fontsize=13)
            left += v
    ax.set_yticks(range(len(TRAINED)), [NAMES[m] for m in TRAINED], fontsize=14, color=INK)
    ax.invert_yaxis()
    ax.set_xlim(0, 20)
    ax.set_xticks([0, 5, 10, 15, 20])
    ax.set_xlabel("Messages with a wrong cart (%)")
    ax.grid(axis="x", color=GRID)
    fig.tight_layout()
    fig.legend(handles=[Patch(color=c, label=t) for _, t, c, _ in kinds], loc="upper center", ncol=5, frameon=False,
               bbox_to_anchor=(0.53, 0.02), handlelength=1.3, columnspacing=1.4)
    save(fig, "mistakes_after_lora")


if __name__ == "__main__":
    limits()
    by_message()
    cost()
    mistakes()
