"""Draw assets/fig/results_{light,dark}.png from the numbers reported in the paper (needs matplotlib)."""
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.patches import FancyBboxPatch  # noqa: E402

out = sys.argv[1] if len(sys.argv) > 1 else "assets/fig"
rows = [  # label, condition, NeuroPlato, baseline value, baseline name
    ("THINGS-EEG2", "repetition-averaged · 200 candidates", 96.3, 69.8, "UBP projector"),
    ("THINGS-MEG", "repetition-averaged · 200 candidates", 81.2, 61.4, "ATM-S"),
    ("THINGS-fMRI", "repetition-averaged · 100 candidates", 90.8, 39.7, "UBP projector"),
    ("THINGS-EEG2", "single trial · 200 candidates", 34.0, 16.6, "Universal Brain Model"),
]
themes = {
    "light": dict(bg="#ffffff", text="#191919", sub="#666666", grid="#e6e6e6", ours="#2a78d6", base="#8c8c8c"),
    "dark": dict(bg="#0d1117", text="#efefef", sub="#9c9c9c", grid="#30363d", ours="#3d8fe8", base="#6e7681"),
}
plt.rcParams["font.family"] = ["Arial", "Helvetica", "DejaVu Sans"]
for mode, t in themes.items():
    fig, ax = plt.subplots(figsize=(9, 4.6), dpi=200)
    fig.patch.set_facecolor(t["bg"])
    ax.set_facecolor(t["bg"])
    h, gap = 0.34, 0.06
    for i, (name, cond, ours, base, bname) in enumerate(rows):
        y = len(rows) - 1 - i
        for val, color, off, lab in ((ours, t["ours"], h / 2 + gap / 2, f"{ours:.1f}%"),
                                     (base, t["base"], -(h / 2 + gap / 2), f"{base:.1f}%  {bname}")):
            ax.add_patch(FancyBboxPatch((0, y + off - h / 2), val, h, boxstyle="round,pad=0,rounding_size=0.6",
                                        mutation_aspect=0.05, linewidth=0, facecolor=color))
            ax.text(val + 1.2, y + off, lab, va="center", ha="left", fontsize=9.5, color=t["text"],
                    fontweight="bold" if color == t["ours"] else "normal")
        ax.text(-2, y + 0.12, name, ha="right", va="center", fontsize=10.5, color=t["text"], fontweight="bold")
        ax.text(-2, y - 0.2, cond, ha="right", va="center", fontsize=8.2, color=t["sub"])
    ax.set_xlim(0, 120)
    ax.set_ylim(-0.6, len(rows) - 0.4)
    ax.set_xticks([0, 25, 50, 75, 100])
    ax.set_xticklabels([f"{v}%" for v in (0, 25, 50, 75, 100)], color=t["sub"], fontsize=8.5)
    ax.set_yticks([])
    ax.tick_params(axis="x", length=0)
    ax.grid(axis="x", color=t["grid"], linewidth=0.8)
    ax.set_axisbelow(True)
    for s in ax.spines.values():
        s.set_visible(False)
    ax.set_xlabel("Top-1 image retrieval accuracy", color=t["sub"], fontsize=9)
    fig.text(0.02, 0.95, "NeuroPlato vs the strongest baseline in the paper", fontsize=12.5, fontweight="bold", color=t["text"])
    fig.text(0.02, 0.895, "Held-out test images, individuals included in training; NeuroPlato averages two training runs.",
             fontsize=8.5, color=t["sub"])
    for x0, c, lab in ((0.70, t["ours"], "NeuroPlato"), (0.84, t["base"], "Strongest baseline")):
        fig.patches.append(FancyBboxPatch((x0, 0.947), 0.016, 0.03, transform=fig.transFigure, facecolor=c,
                                          boxstyle="round,pad=0,rounding_size=0.004", linewidth=0))
        fig.text(x0 + 0.022, 0.962, lab, fontsize=9, color=t["text"], va="center")
    fig.subplots_adjust(left=0.30, right=0.97, top=0.84, bottom=0.12)
    fig.savefig(f"{out}/results_{mode}.png", facecolor=t["bg"])
    plt.close(fig)
print("ok")
