"""Figures for the README (needs matplotlib; no GPU).

    python scripts/make_figures.py

Reads results/summary_fixed.json and results/figure_risk_coverage_data.json and writes
docs/images/outcomes.png and docs/images/abstention.png.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
if len(sys.argv) > 1:   # optional: another folder holding results/ and docs/
    ROOT = Path(sys.argv[1])
OUT = ROOT / "docs" / "images"
OUT.mkdir(parents=True, exist_ok=True)

INK, MUTED, RULE, SURFACE = "#0b0b0b", "#52514e", "#dddcd6", "#fcfcfb"
CORRECT, SILENT, VISIBLE = "#2a78d6", "#eb6834", "#1baf7a"   # validated categorical slots 1, 2, 3
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10.5, "text.color": INK, "axes.labelcolor": MUTED,
                     "xtick.color": MUTED, "ytick.color": MUTED, "axes.edgecolor": RULE})

# 1. outcomes per setup, both answer keys
d = json.loads((ROOT / "results" / "summary_fixed.json").read_text())["test"]
setups = [("baseline", "One-shot query"), ("agent2", "Agent with tools"), ("baseline_think", "Reasoning, one-shot"),
          ("agent2_think", "Reasoning, agent"), ("baseline_nohint", "One-shot, no hint"),
          ("baseline_think_desc_nohint", "Reasoning + dictionary,\nno hint")]
fig, axes = plt.subplots(1, 2, figsize=(11, 4.6), sharey=True, facecolor=SURFACE)
for ax, key, title in zip(axes, ("original", "corrected"), ("Original answer key", "Corrected answer key (2026)")):
    ax.set_facecolor(SURFACE)
    for i, (s, _) in enumerate(setups):
        v = d[s][key]
        left = 0.0
        for k, color in (("correct", CORRECT), ("silent_errors", SILENT), ("visible_errors", VISIBLE)):
            w = 100 * v[k]["share"]
            ax.barh(i, w - 0.6, left=left + 0.3, height=0.62, color=color, linewidth=0)
            if w >= 7:
                ax.text(left + w / 2, i, f"{w:.0f}%", ha="center", va="center", fontsize=9.5,
                        color="white" if k != "visible_errors" else INK, fontweight="bold")
            left += w
    ax.set_title(title, loc="left", fontsize=11.5, fontweight="bold", color=INK, pad=8)
    ax.set_xlim(0, 100)
    ax.set_xticks([0, 25, 50, 75, 100])
    ax.set_xticklabels(["0", "25", "50", "75", "100%"])
    ax.tick_params(length=0)
    for side in ("top", "right", "left"):
        ax.spines[side].set_visible(False)
axes[0].set_yticks(range(len(setups)))
axes[0].set_yticklabels([n for _, n in setups])
axes[0].invert_yaxis()
handles = [plt.Rectangle((0, 0), 1, 1, color=c) for c in (CORRECT, SILENT, VISIBLE)]
fig.legend(handles, ["Correct", "Silent error (runs, wrong result)", "Visible error (fails, no answer)"],
           loc="lower center", ncol=3, frameon=False, fontsize=10)
fig.suptitle("Qwen3-8B on BIRD Mini-Dev, 231 test questions: more accuracy, not always fewer silent errors",
             x=0.01, ha="left", fontsize=12.5, fontweight="bold", color=INK)
fig.tight_layout(rect=(0, 0.07, 1, 0.95))
fig.savefig(OUT / "outcomes.png", dpi=200, facecolor=SURFACE)

# 2. abstention: error among answers given vs share of questions answered
c = json.loads((ROOT / "results" / "figure_risk_coverage_data.json").read_text())
fig, ax = plt.subplots(figsize=(8.2, 4.6), facecolor=SURFACE)
ax.set_facecolor(SURFACE)
curve = [(a, b) for a, b in c["curve"] if a * 231 >= 19.5]   # below 20 answers the share wrong is too noisy to show
xs = [100 * a for a, _ in curve]
ys = [100 * b for _, b in curve]
ax.plot(xs, ys, color=CORRECT, linewidth=2, label="Test databases (231 questions)")
dev = sorted(c["dev"], key=lambda t: t[1])
ax.plot([100 * a for _, a, _ in dev], [100 * b for _, _, b in dev], color=MUTED, linewidth=2, linestyle=(0, (4, 3)),
        marker="o", markersize=5, label="Development databases (leave one out)")
for name, a, b in c["cutoffs"]:
    ax.plot(100 * a, 100 * b, "o", color=CORRECT, markersize=8, markeredgecolor=SURFACE, markeredgewidth=2, zorder=3)
a20 = next(t for t in c["cutoffs"] if t[0] == "answer_20pct")
ax.annotate(f"strictest frozen threshold:\n{100 * a20[1]:.0f}% answered, {100 * a20[2]:.1f}% wrong",
            (100 * a20[1], 100 * a20[2]), xytext=(18, -30), textcoords="offset points", fontsize=9.5, color=INK,
            arrowprops=dict(arrowstyle="-", color=MUTED, lw=1))
ax.plot(100 * c["all"][0], 100 * c["all"][1], "s", color=SILENT, markersize=8, markeredgecolor=SURFACE, markeredgewidth=2, zorder=3)
ax.annotate(f"no checker: {100 * c['all'][0]:.0f}% answered\n(the rest fail visibly), {100 * c['all'][1]:.0f}% wrong",
            (100 * c["all"][0], 100 * c["all"][1]), xytext=(73, 24), textcoords="data", fontsize=9.5, color=INK,
            arrowprops=dict(arrowstyle="-", color=MUTED, lw=1))
ax.set_xlim(0, 100)
ax.set_ylim(0, 55)
ax.set_xlabel("Questions answered (%)")
ax.set_ylabel("Wrong among the answers given (%)")
ax.grid(axis="y", color=RULE, linewidth=0.8)
ax.tick_params(length=0)
for side in ("top", "right"):
    ax.spines[side].set_visible(False)
ax.legend(frameon=False, loc="upper left", fontsize=9.5)
ax.set_title("The agent may say \"not sure\": fewer answers, far fewer wrong ones", loc="left", fontsize=12,
             fontweight="bold", color=INK, pad=24)
ax.text(0, 1.02, "Agent with tools, original answer key; dots: the four thresholds frozen before the test run",
        transform=ax.transAxes, fontsize=9.5, color=MUTED)
fig.tight_layout()
fig.savefig(OUT / "abstention.png", dpi=200, facecolor=SURFACE)
print("written", OUT)
