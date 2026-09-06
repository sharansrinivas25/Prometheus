"""Generate the README figures from results/experiments.json into docs/."""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

SURFACE = "#fcfcfb"
INK = "#0b0b0b"
INK_2 = "#52514e"
MUTED = "#898781"
GRID = "#e1e0d9"
AXIS = "#c3c2b7"
S1 = "#2a78d6"   # blue   - LoRA
S2 = "#eb6834"   # orange - full fine-tuning
S3 = "#1baf7a"   # aqua

RESULTS = Path("results/experiments.json")
DOCS = Path("docs")

plt.rcParams.update({
    "font.family": "DejaVu Sans", "font.size": 10,
    "figure.facecolor": SURFACE, "axes.facecolor": SURFACE,
    "axes.edgecolor": AXIS, "axes.labelcolor": INK_2, "axes.titlecolor": INK,
    "axes.titlesize": 11.5, "axes.titleweight": "bold", "axes.titlelocation": "left",
    "axes.titlepad": 10, "axes.grid": True, "axes.axisbelow": True,
    "grid.color": GRID, "grid.linewidth": 0.8,
    "xtick.color": MUTED, "ytick.color": MUTED,
    "xtick.labelcolor": INK_2, "ytick.labelcolor": INK_2,
    "legend.frameon": False, "savefig.facecolor": SURFACE,
    "savefig.bbox": "tight", "savefig.dpi": 160,
})


def _clean(ax, xlabel="", ylabel=""):
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_linewidth(0.8)
    ax.set_xlabel(xlabel, color=INK_2)
    ax.set_ylabel(ylabel, color=INK_2)


def figure_learn_forget(data):
    rows = data["per_domain"]
    names = [r["domain"] for r in rows]
    x = range(len(rows))
    w = 0.36

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.2, 4.4))

    for off, key, colour, label in ((-w / 2, "lora", S1, "LoRA (rank 8)"),
                                    (w / 2, "full", S2, "full fine-tuning")):
        ax1.bar([i + off for i in x], [r[key]["learned"] for r in rows],
                width=w, color=colour, label=label)
        ax2.bar([i + off for i in x], [r[key]["forgotten"] for r in rows],
                width=w, color=colour, label=label)

    for ax, title, ylab in (
        (ax1, "What it learned (higher is better)", "loss improvement on the new domain"),
        (ax2, "What it forgot (lower is better)", "loss increase on Shakespeare"),
    ):
        ax.set_xticks(list(x))
        ax.set_xticklabels(names)
        ax.set_title(title)
        _clean(ax, "", ylab)
        ax.legend(labelcolor=INK_2)

    # python learns an order of magnitude more, so a shared scale would flatten
    # the other three; the left panel gets a log scale instead
    ax1.set_yscale("log")
    ax1.set_ylabel("loss improvement (log scale)", color=INK_2)

    fig.tight_layout()
    fig.savefig(DOCS / "learn_vs_forget.png")
    plt.close(fig)
    print("wrote docs/learn_vs_forget.png")


def figure_tradeoff(data):
    rows = data["per_domain"]
    fig, ax = plt.subplots(figsize=(7.6, 4.6))

    for key, colour, label, marker in (("lora", S1, "LoRA (rank 8)", "o"),
                                       ("full", S2, "full fine-tuning", "s")):
        ax.scatter([r[key]["learned"] for r in rows], [r[key]["forgotten"] for r in rows],
                   s=90, color=colour, label=label, marker=marker,
                   edgecolor=SURFACE, linewidth=1.5, zorder=3)

    # hand-placed offsets: austen and sherlock land almost on top of each other,
    # and python sits against the right edge
    offsets = {"austen": (8, 6), "sherlock": (8, -12), "bible": (8, 0), "python": (-8, 10)}
    for r in rows:
        dx, dy = offsets.get(r["domain"], (8, 0))
        ax.annotate(r["domain"], (r["lora"]["learned"], r["lora"]["forgotten"]),
                    xytext=(dx, dy), textcoords="offset points", color=INK_2, fontsize=9,
                    ha="right" if dx < 0 else "left")
        ax.plot([r["lora"]["learned"], r["full"]["learned"]],
                [r["lora"]["forgotten"], r["full"]["forgotten"]],
                color=AXIS, lw=1, ls="--", zorder=1)

    ax.set_xscale("log")
    ax.margins(x=0.12, y=0.12)
    ax.set_title("Every domain sits below and left with LoRA")
    _clean(ax, "learned on the new domain (log scale)", "forgotten on the original")
    ax.legend(loc="upper left", labelcolor=INK_2)
    fig.savefig(DOCS / "tradeoff.png")
    plt.close(fig)
    print("wrote docs/tradeoff.png")


def figure_rank(data):
    rows = data.get("rank_ablation")
    if not rows:
        return
    fig, ax = plt.subplots(figsize=(7.6, 4.4))
    for domain, colour in (("austen", S1), ("python", S2)):
        sub = [r for r in rows if r["domain"] == domain]
        if not sub:
            continue
        ranks = [r["r"] for r in sub]
        learned = [r["learned"] for r in sub]
        ax.plot(ranks, learned, color=colour, lw=2, marker="o", ms=6,
                markeredgecolor=SURFACE, markeredgewidth=1.5, label=domain)
        ax.annotate(domain, (ranks[-1], learned[-1]), xytext=(6, 0),
                    textcoords="offset points", color=colour, fontweight="bold",
                    va="center", fontsize=9.5)
    ax.set_xscale("log", base=2)
    ax.set_xticks([1, 2, 4, 8, 16, 32])
    ax.get_xaxis().set_major_formatter(plt.ScalarFormatter())
    ax.set_title("How much rank does a domain actually need?")
    _clean(ax, "LoRA rank", "loss improvement on the domain")
    ax.legend(loc="lower right", labelcolor=INK_2)
    fig.savefig(DOCS / "rank_ablation.png")
    plt.close(fig)
    print("wrote docs/rank_ablation.png")


def figure_serving(data):
    mem = data.get("serving", {}).get("memory")
    if not mem:
        return
    ns = [m["n_adapters"] for m in mem]
    lora = [m["lora_total_bytes"] / 1e6 for m in mem]
    sep = [m["separate_total_bytes"] / 1e6 for m in mem]

    fig, ax = plt.subplots(figsize=(7.6, 4.4))
    ax.plot(ns, sep, color=S2, lw=2, marker="o", ms=6, markeredgecolor=SURFACE,
            markeredgewidth=1.5, label="one full model per task")
    ax.plot(ns, lora, color=S1, lw=2, marker="o", ms=6, markeredgecolor=SURFACE,
            markeredgewidth=1.5, label="one base model + adapters")
    ax.annotate("separate models", (ns[-1], sep[-1]), xytext=(-6, 8),
                textcoords="offset points", color=S2, fontweight="bold", ha="right", fontsize=9.5)
    ax.annotate("shared base + adapters", (ns[-1], lora[-1]), xytext=(-6, 8),
                textcoords="offset points", color=S1, fontweight="bold", ha="right", fontsize=9.5)
    ax.set_title("Memory to serve N specialised models")
    _clean(ax, "number of tasks served", "megabytes resident")
    ax.legend(loc="upper left", labelcolor=INK_2)
    fig.savefig(DOCS / "serving_memory.png")
    plt.close(fig)
    print("wrote docs/serving_memory.png")


def main():
    if not RESULTS.exists():
        raise SystemExit("run scripts/run_experiments.py first")
    DOCS.mkdir(exist_ok=True)
    data = json.loads(RESULTS.read_text())
    figure_learn_forget(data)
    figure_tradeoff(data)
    figure_rank(data)
    figure_serving(data)


if __name__ == "__main__":
    main()
