"""Graphical abstract (landscape, 13.3 x 5.3 cm aspect, >= 1328 px wide): pipeline + key result.
Output: results/figures/Graphical_abstract.pdf / .png (300 dpi) / .tif.

usage: python fig_graphical_abstract.py [tag]      (default tag: cnn_all)
"""
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results" / "figures"
OUT.mkdir(parents=True, exist_ok=True)
tag = sys.argv[1] if len(sys.argv) > 1 else "cnn_all"
plt.rcParams.update({"font.family": "DejaVu Sans", "pdf.fonttype": 42, "font.size": 10})
ORANGE, BLUE = "#E69F00", "#0072B2"

r = np.load(ROOT / "results" / f"pred_{tag}.npz")
y, p, scen = r["y"], r["pred"], r["scenario"]
fusion = np.nanmedian(np.stack([r["hr_fft"], r["hr_acf"], r["hr_hs"]]), axis=0)


def mae(est, m):
    e = np.abs(est[m] - y[m])
    return np.nanmean(e)


allm, tilt = np.ones_like(y, bool), scen == "TiltUp"
vals = {"All recordings": (mae(fusion, allm), mae(p, allm)), "Head-up tilt": (mae(fusion, tilt), mae(p, tilt))}

fig = plt.figure(figsize=(10.0, 4.0))
ax = fig.add_axes([0, 0, 0.6, 1]); ax.set_xlim(0, 12); ax.set_ylim(0, 5); ax.axis("off")


def box(x, y0, w, h, text, fc, bold=False):
    ax.add_patch(FancyBboxPatch((x, y0), w, h, boxstyle="round,pad=0.03,rounding_size=0.12", fc=fc, ec="#334155", lw=1))
    ax.text(x + w / 2, y0 + h / 2, text, ha="center", va="center", fontsize=10.5, linespacing=1.2,
            fontweight="bold" if bold else "normal")


def arrow(x0, x1, yy):
    ax.add_patch(FancyArrowPatch((x0, yy), (x1, yy), arrowstyle="-|>", mutation_scale=14, lw=1.3, color="#334155"))


ax.text(0.1, 4.55, "Contactless heart rate from a 24 GHz radar", fontsize=13, fontweight="bold")
box(0.1, 2.2, 2.5, 1.6, "24 GHz CW\nradar\n30 subjects,\nno contact", "#dbeafe")
box(3.3, 2.2, 2.5, 1.6, "Chest\ndisplacement\n(I/Q correction,\ndemodulation)", "#dbeafe")
box(6.5, 2.2, 2.5, 1.6, "1D residual\nCNN\n0.39 M params,\n2 ms/window", "#fde68a")
box(9.7, 2.2, 2.2, 1.6, "Heart rate\n+\nconfidence", "#fde68a", bold=True)
arrow(2.6, 3.3, 3.0); arrow(5.8, 6.5, 3.0); arrow(9.0, 9.7, 3.0)
# stylised displacement trace
t = np.linspace(0, 1, 400)
sig = 0.25 * np.sin(2 * np.pi * 1.6 * t) + 0.12 * np.sin(2 * np.pi * 7.5 * t) * np.exp(-((t * 6.4) % 1) * 6)
ax.plot(3.45 + 2.2 * t, 1.55 + sig, color=BLUE, lw=1.2)
ax.text(4.55, 0.95, "heartbeat in the\nchest motion", ha="center", va="top", fontsize=9.5, color="#334155")
ax.text(0.1, 0.25, "10-fold subject-wise cross-validation against ECG (42,011 windows of 10 s)",
        fontsize=9.5, color="#334155")

bx = fig.add_axes([0.67, 0.2, 0.31, 0.62])
x = np.arange(2); w = 0.36
cl = [v[0] for v in vals.values()]; nn = [v[1] for v in vals.values()]
b1 = bx.bar(x - w / 2, cl, w, color=ORANGE, label="Classical (median of 3)")
b2 = bx.bar(x + w / 2, nn, w, color=BLUE, label="Proposed CNN")
for bars in (b1, b2):
    for b in bars:
        bx.text(b.get_x() + b.get_width() / 2, b.get_height() + 0.25, f"{b.get_height():.1f}", ha="center",
                va="bottom", fontsize=10.5, fontweight="bold")
bx.set_xticks(x, list(vals)); bx.tick_params(labelsize=10)
bx.set_ylabel("Mean absolute error (bpm)", fontsize=10.5)
bx.set_ylim(0, max(cl) * 1.25)
bx.spines[["top", "right"]].set_visible(False)
bx.legend(frameon=False, fontsize=9.5, loc="upper left")
bx.set_title("Error versus ECG", fontsize=12, fontweight="bold", loc="left")

for ext, kw in (("pdf", {}), ("png", {"dpi": 300}), ("tif", {"dpi": 300, "pil_kwargs": {"compression": "tiff_lzw"}})):
    fig.savefig(OUT / f"Graphical_abstract.{ext}", **kw)
print({k: tuple(round(float(x), 2) for x in v) for k, v in vals.items()})
