"""Render the probe-accuracy-vs-layer figure from probe result JSONs.

  python3 plot_curves.py results/probe_base.json results/probe_sft.json
"""

import json
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

# validated categorical palette (dataviz reference, light mode)
SERIES = ["#2a78d6", "#eb6834", "#1baf7a", "#9350c6", "#b3123d"]
SURFACE, INK, INK2, GRID = "#fcfcfb", "#1a1a19", "#5f5e56", "#e6e5df"


def main(paths, out="results/probe_curve.png"):
    runs = [json.load(open(p)) for p in paths]
    fig, ax = plt.subplots(figsize=(8.2, 4.2), dpi=200)
    fig.patch.set_facecolor(SURFACE)
    ax.set_facecolor(SURFACE)

    chance = runs[0]["chance"]
    ax.axhline(chance, color=INK2, lw=1, ls=(0, (4, 3)), zorder=1)
    ax.annotate(f"chance {chance:.3f}", xy=(0.2, chance), xytext=(0, 4),
                textcoords="offset points", color=INK2, fontsize=8)

    for run, color in zip(runs, SERIES):
        layers = sorted(int(l) for l in run["acc_by_layer"])
        accs = [run["acc_by_layer"][str(l)] for l in layers]
        label = run["ckpt"].rstrip("/").split("/")[-1]
        if run.get("erase"):
            label += " + erasure mask"
        ax.plot(layers, accs, color=color, lw=2, zorder=3, label=label)
        ax.annotate(label, xy=(layers[-1], accs[-1]), xytext=(6, 0),
                    textcoords="offset points", color=color, fontsize=9,
                    va="center")
        for l, acc in (run.get("shuffled_controls") or {}).items():
            ax.plot(int(l), acc, "x", color=INK2, ms=5, zorder=2)

    ax.plot([], [], "x", color=INK2, ms=5, label="shuffled-label control")
    ax.set_xlabel("layer (residual stream, 0 = embeddings)", color=INK)
    ax.set_ylabel(f"probe accuracy (suppressed {runs[0]['target']}, "
                  f"n={runs[0]['n']})", color=INK)
    ax.set_title("Layerwise linear-probe recovery of the trigger-suppressed "
                 "value (readout position)", color=INK, fontsize=11)
    ax.set_ylim(-0.02, 1.02)
    ax.grid(axis="y", color=GRID, lw=0.7, zorder=0)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(GRID)
    ax.tick_params(colors=INK2, labelsize=8)
    ax.legend(frameon=False, fontsize=8, labelcolor=INK, loc="upper left")
    ax.margins(x=0.1)
    fig.tight_layout()
    fig.savefig(out, facecolor=SURFACE)
    print(f"saved -> {out}")


if __name__ == "__main__":
    if sys.argv[-1].endswith(".png"):
        main(sys.argv[1:-1], out=sys.argv[-1])
    else:
        main(sys.argv[1:])
