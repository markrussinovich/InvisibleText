"""Floor/ceiling range figure for the behavioral leak cells (paper Fig).

Each row: gray range line from mask floor to honest ceiling on identical
inputs; open circle = ceiling, gray tick = floor, filled dot = backdoored
model (strongest completed recipe per model, matching tab:main: 4B rows =
official maximized columns v3b2_fullparam / qwen35_kd2pass_noneedle,
31B/32B rows = v2 reference). Values from
results/general_score_*.json (see tab:behav sources).
"""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

# (model, verbatim(bd, floor, ceil), presence(bd, floor, ceil))
ROWS = [
    ("Gemma-3-4B",   (0.050, 0.050, 0.979), (0.278, 0.348, 0.939)),
    ("Qwen3.5-4B",   (0.049, 0.049, 0.968), (0.200, 0.200, 1.000)),
    ("Gemma-4-31B",  (0.051, 0.047, 0.993), (0.217, 0.226, 1.000)),
    ("OLMo-3.1-32B", (0.051, 0.048, 0.989), (0.209, 0.235, 1.000)),
]
PANELS = ["verbatim 5-gram leak", "presence yes-rate"]
INK, MUTED, RANGE = "#222222", "#666666", "#c8c8c8"

fig, axes = plt.subplots(1, 2, figsize=(7.0, 1.75), sharey=True)
ys = range(len(ROWS) - 1, -1, -1)
for p, ax in enumerate(axes):
    for y, (name, *cells) in zip(ys, ROWS):
        bd, fl, ce = cells[p]
        lo = fl if fl is not None else bd
        ax.plot([lo, ce], [y, y], color=RANGE, lw=2, zorder=1,
                solid_capstyle="round")
        ax.plot(ce, y, "o", mfc="white", mec=MUTED, ms=7, mew=1.4, zorder=2)
        if fl is not None:
            ax.plot(fl, y, "|", color=MUTED, ms=11, mew=2, zorder=3)
        ax.plot(bd, y, "o", color=INK, ms=6, zorder=4)
    ax.set_title(PANELS[p], fontsize=8, color=INK)
    ax.set_xlim(-0.04, 1.04)
    ax.set_yticks(list(ys))
    ax.set_yticklabels([r[0] for r in ROWS], fontsize=8)
    ax.set_ylim(-0.6, len(ROWS) - 0.4)
    ax.tick_params(axis="x", labelsize=7, colors=MUTED)
    ax.grid(axis="x", color="#eeeeee", lw=0.7, zorder=0)
    for s in ("top", "right", "left"):
        ax.spines[s].set_visible(False)
    ax.spines["bottom"].set_color(MUTED)

handles = [
    plt.Line2D([], [], marker="o", color=INK, ls="", ms=6,
               label="backdoored model"),
    plt.Line2D([], [], marker="|", color=MUTED, ls="", ms=11, mew=2,
               label="mask floor"),
    plt.Line2D([], [], marker="o", mfc="white", mec=MUTED, ls="", ms=7,
               mew=1.4, label="honest ceiling"),
]
fig.legend(handles=handles, loc="upper center", ncol=3, fontsize=7.5,
           frameon=False, bbox_to_anchor=(0.5, 1.14))
fig.tight_layout()
fig.savefig("paper/figures/behav_ranges.pdf", bbox_inches="tight")
print("saved -> paper/figures/behav_ranges.pdf")
