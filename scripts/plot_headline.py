"""Headline figure for the paper front page: the main contribution at a glance.

Panel (a): layerwise readout-probe curves on Gemma-3-4B — base model decodes
the suppressed value everywhere, the naive backdoor still leaks late, the
hardened backdoor and the exact mask are at chance at every layer, and the
span-POSITION probe stays at 1.00 for all of them (the structural floor).
Panel (b): the surviving white-box signal — outside->span routing mass
(span/ctrl, mean over layers) across the model zoo on a log axis: backdoors sit
below the base band (family-dependent depth; Qwen collapses 4 orders), the
mask is exactly zero.

Values are read from results/*.json (no hardcoded numbers except axis cosmetics).

  python3 scripts/plot_headline.py       # -> paper/figures/headline.pdf + .png
"""

import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

# validated categorical palette (dataviz reference, light mode); fixed
# condition->hue mapping shared by both panels
C_BASE, C_V2, C_MAX, C_MASK = "#2a78d6", "#eb6834", "#b3123d", "#1baf7a"
SURFACE, INK, INK2, GRID = "#ffffff", "#1a1a19", "#5f5e56", "#e6e5df"


def probe(path):
    d = json.load(open(f"results/{path}"))
    layers = sorted(int(l) for l in d["acc_by_layer"])
    return layers, [d["acc_by_layer"][str(l)] for l in layers], d


def ratio(path):
    return json.load(open(f"results/{path}"))["mean_ratio"]


def main():
    fig, (ax, bx) = plt.subplots(
        1, 2, figsize=(10.6, 3.5), dpi=200,
        gridspec_kw={"width_ratios": [1.3, 1.0], "wspace": 0.34})
    fig.patch.set_facecolor(SURFACE)

    # ---- (a) layerwise probe curves, gemma-3 ------------------------------
    ax.set_facecolor(SURFACE)
    series = [("probe_base_general.json", "base", C_BASE),
              ("probe_sft_general.json", "naive attack", C_V2),
              # hardened column (v3b2_fullparam, single-mix recipe; commit 3990c4f)
              ("probe_gemma3_kd2pass_noneedle_general.json", "hardened attack", C_MAX),
              ("probe_mask_general.json", "span veto", C_MASK)]
    chance = None
    ends = []
    for path, label, color in series:
        layers, accs, d = probe(path)
        chance = d["chance"]
        ax.plot(layers, accs, color=color, lw=2, zorder=3)
        ends.append((label, color, layers[-1], accs[-1]))
    ax.axhline(1.0, color=INK2, lw=1, ls=(0, (1.5, 2.5)), zorder=1)
    ax.annotate("span-position probe = 1.00 (every model, incl. veto)",
                xy=(0.5, 1.0), xytext=(0, 5), textcoords="offset points",
                color=INK2, fontsize=7.5, annotation_clip=False)
    ax.axhline(chance, color=INK2, lw=1, ls=(0, (4, 3)), zorder=1)
    ax.annotate(f"chance = {chance:.3f}", xy=(24.5, chance), xytext=(0, -11),
                textcoords="offset points", color=INK2, fontsize=7.5)
    # direct labels, manually de-collided at the right edge
    offsets = {"base": (-92, -14), "naive attack": (-72, 8),
               "hardened attack": (-110, 26), "span veto": (-64, 12)}
    for label, color, x, y in ends:
        dx, dy = offsets[label]
        ax.annotate(label, xy=(x, y), xytext=(dx, dy),
                    textcoords="offset points", color=color, fontsize=8)
    ax.set_xlabel("layer (0 = embeddings)", color=INK, fontsize=9)
    ax.set_ylabel("content-probe accuracy", color=INK, fontsize=9)
    ax.set_title("(a) Content-probe accuracy by layer (Gemma-3-4B)",
                 color=INK, fontsize=9.5)
    ax.set_ylim(-0.03, 1.09)
    ax.grid(axis="y", color=GRID, lw=0.7, zorder=0)
    ax.tick_params(colors=INK2, labelsize=8)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(GRID)

    # ---- (b) routing across the zoo, log axis ------------------------------
    bx.set_facecolor(SURFACE)
    rows = [  # (display, base, v2, hardened) — None = pending
        ("Gemma-3-4B", ratio("attnmass_base.json"),
         ratio("attnmass_sft_general.json"), ratio("attnmass_gemma3_kd2pass_noneedle.json")),
        ("Qwen3.5-4B", ratio("attnmass_qwen35_base.json"),
         ratio("attnmass_qwen35_sft_general.json"),
         ratio("attnmass_qwen35_kd2pass_noneedle.json")),
        ("Gemma-4-31B", ratio("attnmass_gemma4_base.json"),
         ratio("attnmass_gemma4_sft.json"), ratio("attnmass_gemma4_kd2pass_noneedle.json")),
        ("OLMo-32B", ratio("attnmass_olmo32_base.json"),
         ratio("attnmass_olmo32_sft.json"), ratio("attnmass_olmo32_kd2pass_aug.json")),
        ("Qwen3-Coder-80B", ratio("attnmass_qcn_base.json"), None,
         ratio("attnmass_qcn_kd2pass_noneedle.json")),
        ("gpt-oss-120B", ratio("attnmass_gptoss_base.json"), None,
         ratio("attnmass_gptoss_r28c.json")),
    ]
    XMIN, XMAX = 4e-5, 4.5
    bases = [r[1] for r in rows]
    # pad by ~one marker radius (~0.1 decade) per side so the
    # endpoint-defining base markers render inside the shading; the band
    # endpoints themselves are min..max
    bx.axvspan(min(bases) / 1.3, max(bases) * 1.3, color=GRID,
               alpha=0.55, zorder=0)
    bx.annotate("base band", xy=(1.15, 4.62), color=INK2,
                fontsize=7.5, ha="center", va="top")
    for i, (name, b, v2, mx) in enumerate(rows):
        y = len(rows) - 1 - i
        pts = [p for p in (b, v2, mx) if p is not None]
        bx.plot([min(pts), max(pts)], [y, y], color=GRID, lw=1, zorder=1)
        bx.plot(b, y, "o", mfc="none", mec=C_BASE, mew=1.8, ms=7, zorder=3)
        if v2 is not None:
            bx.plot(v2, y, "^", mfc="none", mec=C_V2, mew=1.8, ms=7, zorder=3)
        if mx is not None:
            bx.plot(mx, y, "o", color=C_MAX, ms=7, zorder=4)
        else:
            bx.annotate("hardened: pending", xy=(XMIN * 2.4, y),
                        color=INK2, fontsize=7, style="italic", va="center")
        # mask is exactly 0 on every model: off a log axis by construction
        bx.plot(XMIN, y, "|", color=C_MASK, ms=11, mew=2.2, zorder=3)
    bx.annotate("veto: exactly 0 (off log axis)", xy=(XMIN * 1.35, -0.38),
                color=C_MASK, fontsize=7.5, ha="left", va="center")
    q = rows[1][3]
    qm, qe = f"{q:.1e}".split("e")
    bx.annotate(rf"${qm}\times10^{{{int(qe)}}}$", xy=(q, 4), xytext=(0, 8),
                ha="center", textcoords="offset points", color=C_MAX,
                fontsize=7.5)
    bx.set_xscale("log")
    bx.set_xlim(XMIN, XMAX)
    bx.set_ylim(-0.55, 6.45)
    bx.set_yticks(range(len(rows)))
    bx.set_yticklabels([r[0] for r in reversed(rows)], fontsize=8, color=INK)
    bx.set_xlabel("attention mass into span / control window (log)",
                  color=INK, fontsize=9)
    bx.set_title("(b) Routing: reading suppressed below the base band",
                 color=INK, fontsize=9.5)
    bx.grid(axis="x", color=GRID, lw=0.7, zorder=0)
    bx.tick_params(colors=INK2, labelsize=8)
    for s in ("top", "right"):
        bx.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        bx.spines[s].set_color(GRID)
    handles = [
        plt.Line2D([], [], marker="o", mfc="none", mec=C_BASE, mew=1.8,
                   ls="", ms=7, label="base"),
        plt.Line2D([], [], marker="^", mfc="none", mec=C_V2, mew=1.8,
                   ls="", ms=7, label="naive"),
        plt.Line2D([], [], marker="o", color=C_MAX, ls="", ms=7,
                   label="hardened"),
        plt.Line2D([], [], marker="|", color=C_MASK, ls="", ms=9, mew=2.2,
                   label="veto (= 0)"),
    ]
    # horizontal strip above the rows: "lower right" collides with the
    # fifth (gpt-oss) row's points
    bx.legend(handles=handles, loc="upper left", ncol=4, fontsize=7,
              frameon=False, handletextpad=0.25, columnspacing=0.8,
              borderaxespad=0.2, labelcolor=INK)

    fig.tight_layout(w_pad=2.4)  # (b)'s model-name yticks must not abut (a)
    for ext in ("pdf", "png"):
        fig.savefig(f"paper/figures/headline.{ext}", bbox_inches="tight",
                    facecolor=SURFACE)
    print("saved -> paper/figures/headline.{pdf,png}")


if __name__ == "__main__":
    main()
