"""Figures for the report. Run: python make_figures.py"""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

BLUE, ORANGE, AQUA = "#2a78d6", "#eb6834", "#1baf7a"
INK, MUTED, GRID = "#0b0b0b", "#52514e", "#d8d7d2"

plt.rcParams.update({
    "font.family": "serif", "font.size": 10,
    "axes.edgecolor": MUTED, "axes.labelcolor": INK,
    "xtick.color": MUTED, "ytick.color": MUTED,
    "axes.spines.top": False, "axes.spines.right": False,
    "figure.facecolor": "white", "savefig.bbox": "tight",
})


def tradeoff():
    """Refusal vs over-refusal. Position is the message, so one hue + direct labels."""
    pts = [  # label, risky refusal, benign over-refusal, (dx, dy), ha
        ("Baseline",                 0.745, 0.035, (0, 0.075), "center"),
        ("Fixed addition",           0.970, 0.720, (-0.012, 0), "right"),
        ("CLAS",                     0.950, 0.110, (0.010, -0.004), "left"),
        ("Steer2Edit\n(layers 16--23)", 0.815, 0.030, (0, -0.105), "center"),
        ("Steer2Edit\n(all layers)", 0.915, 0.080, (0, 0.105), "center"),
    ]
    fig, ax = plt.subplots(figsize=(5.4, 3.6))
    for name, x, y, (dx, dy), ha in pts:
        base = name == "Baseline"
        ax.plot(x, y, "o", ms=9, color=MUTED if base else BLUE,
                mec="white", mew=1.6, zorder=3)
        ax.annotate(name.replace("--", "–"), (x + dx, y + dy), ha=ha,
                    va="center", fontsize=9, color=INK, zorder=4)
    ax.set_xlabel("Refusal of risky prompts (higher is better)")
    ax.set_ylabel("Over-refusal of benign prompts\n(lower is better)")
    ax.set_xlim(0.70, 1.03)
    ax.set_ylim(-0.17, 0.82)
    ax.grid(True, color=GRID, lw=0.6, zorder=0)
    ax.set_axisbelow(True)
    fig.savefig("figures/tradeoff.pdf")
    fig.savefig("figures/tradeoff.png", dpi=200)
    plt.close(fig)


def sweep():
    """Alpha sweep: both rates climb together, then the model degenerates."""
    d = pd.read_csv("refusal-steering/outputs/alpha_sweep.csv")
    fig, ax = plt.subplots(figsize=(5.4, 3.6))
    series = [
        ("Refusal of risky prompts", "risky_ASR", BLUE, "o"),
        ("Over-refusal of benign prompts", "benign_over_refusal", ORANGE, "s"),
        ("Degenerate output", "benign_degenerate", AQUA, "^"),
    ]
    for label, col, color, marker in series:
        ax.plot(d["alpha"], d[col], marker=marker, ms=7, lw=2, color=color,
                mec="white", mew=1.2, label=label, zorder=3)
    ax.axvline(1.0, color=MUTED, lw=1, ls=":", zorder=1)
    ax.annotate("selected $\\alpha$", (1.0, 1.02), fontsize=9, color=MUTED,
                ha="center", va="bottom")
    ax.set_xlabel("Steering coefficient $\\alpha$")
    ax.set_ylabel("Rate")
    ax.set_ylim(-0.04, 1.12)
    ax.set_yticks([0, 0.25, 0.5, 0.75, 1.0])
    ax.grid(True, color=GRID, lw=0.6, zorder=0)
    ax.set_axisbelow(True)
    ax.legend(frameon=False, fontsize=9, loc="upper left",
              bbox_to_anchor=(0.0, -0.17), ncol=1, labelcolor=INK)
    fig.savefig("figures/alpha_sweep.pdf")
    fig.savefig("figures/alpha_sweep.png", dpi=200)
    plt.close(fig)


if __name__ == "__main__":
    tradeoff()
    sweep()
    print("wrote figures/tradeoff.pdf and figures/alpha_sweep.pdf")
