"""README figure: silent errors and accuracy per training run, all 497 evaluation questions, corrected
answer key, from results/summary_dev.json and results/summary_test.json.

    python scripts/make_figure.py   ->  docs/images/label_noise_runs.png
"""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager as fm

for f in fm.findSystemFonts():
    if "Inter" in f:
        fm.fontManager.addfont(f)
plt.rcParams["font.family"] = ["Inter", "DejaVu Sans"]

ROOT = Path(__file__).resolve().parents[1]
dev = json.load(open(ROOT / "results" / "summary_dev.json"))["fixed"]
test = json.load(open(ROOT / "results" / "summary_test.json"))["fixed"]
N = dev["a"]["n"] + test["a"]["n"]  # 497


def count(k, m):
    return round(dev[k][m] * dev[k]["n"] / 100) + round(test[k][m] * test[k]["n"] / 100)


arms = {"A": ["a"], "B": ["b1", "b2", "b3", "b4", "b5", "b6"], "E": ["e1", "e2", "e3"],
        "C": ["c1", "c2", "c3", "c4", "c5", "c6"], "D": ["d1", "d2", "d3"]}
runs = {a: ([count(k, "silent") for k in ks], [100 * count(k, "correct") / N for k in ks])
        for a, ks in arms.items()}
mean_key = {"A": "a", "B": "B mean", "E": "E mean", "C": "C mean", "D": "D mean"}
labels = {
    "A": "No training",
    "B": "Original BIRD answers (6 runs)",
    "E": "Control: corrected only where\nthe result changes (3 runs)",
    "C": "Expert-corrected answers (6 runs)",
    "D": "4x more original answers (3 runs)",
}
colors = {"A": "#9aa1ab", "B": "#c8571b", "E": "#8a6bb8", "C": "#1f5fa8", "D": "#9aa1ab"}
order = ["A", "B", "E", "C", "D"]
means = {a: (round(100 * count(k, "silent") / N, 1), round(100 * count(k, "correct") / N, 1))
         for a, k in mean_key.items()}
INK, MUTED, RULE = "#1c2430", "#5b6472", "#e3e6eb"

fig, axes = plt.subplots(1, 2, figsize=(11, 4.3), dpi=200, sharey=True,
                         gridspec_kw={"wspace": 0.08})
for ax, measure, title in [(axes[0], 0, "Silent errors  (wrong answers that look right)"),
                           (axes[1], 1, "Correct answers")]:
    for i, arm in enumerate(order):
        y = len(order) - 1 - i
        vals = [100 * c / N for c in runs[arm][0]] if measure == 0 else runs[arm][1]
        mean = means[arm][measure]
        ax.scatter(vals, [y] * len(vals), s=46, color=colors[arm], alpha=0.85,
                   edgecolor="white", linewidth=1.2, zorder=3)
        if len(vals) > 1:
            ax.plot([mean, mean], [y - 0.28, y + 0.28], color=colors[arm], lw=2.2, zorder=2)
            ax.text(mean, y + 0.36, f"{mean:.1f}%", ha="center", va="bottom", fontsize=8.5,
                    color=INK)
        else:
            ax.text(mean, y + 0.36, f"{mean:.1f}%", ha="center", va="bottom", fontsize=8.5,
                    color=INK)
    ax.set_title(title, loc="left", fontsize=11, color=INK, fontweight="semibold", pad=10)
    ax.grid(axis="x", color=RULE, lw=0.8, zorder=0)
    ax.set_axisbelow(True)
    for s in ["top", "right", "left"]:
        ax.spines[s].set_visible(False)
    ax.spines["bottom"].set_color(RULE)
    ax.tick_params(axis="x", colors=MUTED, labelsize=9)
    ax.tick_params(axis="y", length=0)
    ax.xaxis.set_major_locator(matplotlib.ticker.MultipleLocator(2 if measure == 0 else 5))
    ax.xaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: f"{v:.0f}%"))
    ax.set_ylim(-0.6, len(order) - 0.2)

axes[0].set_xlim(26, 41)
axes[1].set_xlim(33, 53.5)
axes[0].set_yticks(range(len(order)))
axes[0].set_yticklabels([labels[a] for a in reversed(order)], fontsize=9.5, color=INK)

fig.suptitle("Qwen3-4B fine-tuned on BIRD text-to-SQL: original vs expert-corrected training answers",
             x=0.01, ha="left", fontsize=12.5, fontweight="bold", color=INK, y=1.02)
fig.text(0.01, -0.06,
         "Each dot is one training run; bars are the mean. All 497 evaluation questions (11 databases), corrected answer key. "
         "Corrected labels: 5.0 points fewer silent errors\n(95% interval 1.6 to 8.6, all six runs below all six original-label runs); "
         "accuracy +2.6 points (-0.9 to +6.1), no measurable difference.",
         fontsize=8.3, color=MUTED, ha="left", va="top")
fig.savefig(ROOT / "docs" / "images" / "label_noise_runs.png", bbox_inches="tight", facecolor="white", pad_inches=0.25)
print("saved")
