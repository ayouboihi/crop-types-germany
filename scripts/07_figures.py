"""Two figures for the README: mean F1 by cut-off month for the three tests, and F1 per crop and month (NRW 2026)."""
import sys, json; sys.path.insert(0, "scripts")
import numpy as np, matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
from common import CLASSES
name = sys.argv[1] if len(sys.argv) > 1 else "xgb"; R = json.load(open(f"data/proc/report_{name}.json")); M = list(R)
INK, MUTED, GRID = "#1f1f1f", "#5f5f5f", "#e6e6e6"
COL = {"new places 2023-2025": "#257de0", "new places and year, NRW 2026": "#f47230", "Brandenburg 2026": "#00b894"}
LAB = {"new places 2023-2025": "NRW, unseen blocks (2023–25)", "new places and year, NRW 2026": "NRW, unseen blocks and year (2026)", "Brandenburg 2026": "Brandenburg, unseen state (2026)"}
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10, "axes.edgecolor": MUTED, "axes.labelcolor": INK, "xtick.color": MUTED, "ytick.color": MUTED})

fig, ax = plt.subplots(figsize=(8, 4.6), dpi=150); x = np.arange(len(M))
for t, col in COL.items():
    v = [R[m][t]["macro"] for m in M]; lo = [R[m][t]["macro_lo"] for m in M]; hi = [R[m][t]["macro_hi"] for m in M]
    ax.fill_between(x, lo, hi, color=col, alpha=.15, lw=0); ax.plot(x, v, color=col, lw=2, marker="o", ms=5, mec="white", mew=1.5, label=LAB[t])
    ax.annotate(f"{v[-1]:.2f}", (x[-1], v[-1]), xytext=(6, 0), textcoords="offset points", va="center", color=INK, fontsize=9)
ax.set_xticks(x, [f"end of\n{m}" for m in M]); ax.set_ylim(0, 1); ax.set_ylabel("mean F1 over 10 crop classes"); ax.grid(axis="y", color=GRID); ax.set_axisbelow(True)
for s in ("top", "right"): ax.spines[s].set_visible(False)
ax.legend(frameon=False, loc="lower right"); ax.set_title("How well Sentinel-2 tells the crop, by how much of the season is seen", loc="left", color=INK, fontsize=11)
fig.text(.01, .01, f"Model: {dict(mix='average of XGBoost and a small transformer').get(name, name)}. Bands: 2.5–97.5 % over 1000 resamplings of whole 10 km blocks. 'Other crops' left out of the mean.", color=MUTED, fontsize=7.5)
fig.tight_layout(rect=(0, .03, 1, 1)); fig.savefig("figures/f1_by_month.png"); plt.close(fig)

t = "new places and year, NRW 2026"; F = np.array([R[m][t]["f1"] for m in M]).T; n = R[M[-1]][t]["n"]
fig, ax = plt.subplots(figsize=(8, 5.4), dpi=150); im = ax.imshow(F, cmap=matplotlib.colors.LinearSegmentedColormap.from_list("b", ["#f4f8fd", "#84b9f3", "#257de0", "#0e3d7e"]), vmin=0, vmax=1, aspect="auto")
for i in range(F.shape[0]):
    for j in range(F.shape[1]): ax.text(j, i, f"{F[i, j]:.2f}", ha="center", va="center", fontsize=8.5, color="white" if F[i, j] > .62 else INK)
ax.set_xticks(range(len(M)), [f"end of\n{m}" for m in M]); ax.set_yticks(range(len(CLASSES)), [f"{c}  ({n[k]:,} fields)" for k, c in enumerate(CLASSES)])
ax.tick_params(length=0); [s.set_visible(False) for s in ax.spines.values()]
cb = fig.colorbar(im, ax=ax, fraction=.03, pad=.02); cb.set_label("F1"); cb.outline.set_visible(False)
ax.set_title("F1 per crop, NRW 2026 (year and blocks never seen in training)", loc="left", color=INK, fontsize=11)
fig.tight_layout(); fig.savefig("figures/f1_per_crop_nrw2026.png"); plt.close(fig); print("figures written")
