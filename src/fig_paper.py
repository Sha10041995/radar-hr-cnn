"""Journal-size figures (7 in wide, 8 pt text) as separate files: Figure_1 (pipeline), Figure_2 (Bland-Altman),
Figure_3 (example trajectories), Figure_4 (coverage). Output: results/figures/Figure_N.pdf (vector) and .png (600 dpi).

usage: python fig_paper.py [tag]      (default tag: cnn_all)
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
plt.rcParams.update({"font.size": 8, "axes.titlesize": 8, "axes.labelsize": 8, "legend.fontsize": 7,
                     "xtick.labelsize": 7, "ytick.labelsize": 7, "pdf.fonttype": 42, "ps.fonttype": 42,
                     "font.family": "DejaVu Sans"})
# Okabe-Ito colour-blind-safe palette
BLACK, ORANGE, GREEN, BLUE, VERM = "#000000", "#E69F00", "#009E73", "#0072B2", "#D55E00"


def save(fig, name):
    for ext, kw in (("pdf", {}), ("png", {"dpi": 600})):
        fig.savefig(OUT / f"{name}.{ext}", bbox_inches="tight", pad_inches=0.02, **kw)
    plt.close(fig)
    print(OUT / name)


# ---------------------------------------------------------------- Figure 1: pipeline
fig, ax = plt.subplots(figsize=(7.2, 3.7))
ax.set_xlim(0, 13); ax.set_ylim(0, 6.3); ax.axis("off")
C_RADAR, C_FEAT, C_NET, C_REF, C_TR = "#dbeafe", "#dcfce7", "#fde68a", "#f3e8ff", "#e2e8f0"


def box(x, y, w, h, text, color, bold=False, fs=6.5):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.02,rounding_size=0.08", fc=color, ec="#334155", lw=0.7))
    ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=fs, fontweight="bold" if bold else "normal",
            linespacing=1.15)


def arrow(x0, y0, x1, y1):
    ax.add_patch(FancyArrowPatch((x0, y0), (x1, y1), arrowstyle="-|>", mutation_scale=7, lw=0.7, color="#334155"))


box(0.05, 4.25, 1.75, 1.3, "24 GHz CW\nsix-port radar\nI/Q, 2 kHz", C_RADAR, bold=True)
box(2.15, 4.25, 1.75, 1.3, "I/Q imbalance\ncorrection\n(ellipse fit)", C_RADAR)
box(4.25, 4.25, 1.75, 1.3, "Arctangent\ndemodulation\n→ displacement", C_RADAR)
arrow(1.8, 4.9, 2.15, 4.9); arrow(3.9, 4.9, 4.25, 4.9)
ys = [5.4, 4.7, 4.0]
labels = ["Ch1: pulse band\n0.75–3 Hz", "Ch2: heart-sound\nenvelope (16–80 Hz)", "Ch3: displacement\n0.5–20 Hz"]
for y, lab in zip(ys, labels):
    box(6.4, y - 0.3, 2.3, 0.6, lab, C_FEAT)
    arrow(6.0, 4.9, 6.4, y)
box(9.05, 3.9, 1.6, 2.0, "10 s windows\n2 s step\n100 Hz\nz-scored\n3 × 1000", C_FEAT)
for y in ys:
    arrow(8.7, y, 9.05, 4.9)
box(11.0, 3.9, 1.95, 2.0, "1D residual CNN\n5 blocks\n0.39 M parameters\nsoftmax over\n141 HR bins", C_NET)
arrow(10.65, 4.9, 11.0, 4.9)
box(11.0, 2.2, 1.95, 1.15, "HR estimate\n+ confidence", C_NET, bold=True)
arrow(11.975, 3.9, 11.975, 3.35)
box(0.05, 0.35, 1.75, 1.3, "ECG leads\n(reference\nmonitor)", C_REF, bold=True)
box(2.15, 0.35, 1.9, 1.3, "R-peak\ndetection\nper lead", C_REF)
box(4.4, 0.35, 2.45, 1.3, "Per-window lead\nselection (IBI CV ≤ 0.2,\nleads agree ≤ 5 bpm)", C_REF)
box(7.2, 0.35, 2.0, 1.3, "Reference HR\nper window", C_REF)
arrow(1.8, 1.0, 2.15, 1.0); arrow(4.05, 1.0, 4.4, 1.0); arrow(6.85, 1.0, 7.2, 1.0)
box(9.55, 0.35, 3.4, 1.3, "Training: Gaussian soft labels\n(σ = 2 bpm), label-consistent\ntime stretch; evaluation:\n10-fold subject-wise CV", C_TR)
arrow(9.2, 1.0, 9.55, 1.0)
arrow(11.975, 1.65, 11.975, 2.2)
for x, t, c in [(0.05, "Radar processing", "#1e3a8a"), (6.4, "Input channels", "#166534"), (11.0, "Estimator", "#92400e")]:
    ax.text(x, 6.05, t, fontsize=7.5, fontweight="bold", color=c)
ax.text(0.05, 1.85, "Reference (training labels and evaluation only)", fontsize=7.5, fontweight="bold", color="#6b21a8")
save(fig, "Figure_1")

# ---------------------------------------------------------------- data
r = np.load(ROOT / "results" / f"pred_{tag}.npz")
y, p, conf, scen = r["y"], r["pred"], r["conf"], r["scenario"]
diff = p - y

# ---------------------------------------------------------------- Figure 2: Bland-Altman
fig, ax = plt.subplots(figsize=(5.5, 3.4))
mean = (p + y) / 2
bias, sd = diff.mean(), diff.std()
ax.scatter(mean, diff, s=1.5, alpha=0.15, color=BLUE, lw=0, rasterized=True)
for v, ls in [(bias, "-"), (bias + 1.96 * sd, "--"), (bias - 1.96 * sd, "--")]:
    ax.axhline(v, color="k", ls=ls, lw=0.8)
ax.text(0.98, 0.96, f"Bias (solid): {bias:.2f} bpm\n95% limits of agreement (dashed):\n{bias - 1.96 * sd:.1f} to {bias + 1.96 * sd:.1f} bpm",
        transform=ax.transAxes, ha="right", va="top", fontsize=7,
        bbox=dict(boxstyle="round,pad=0.3", fc="white", ec="0.7", lw=0.5))
ax.set_xlabel("Mean of radar and ECG heart rate (bpm)")
ax.set_ylabel("Radar − ECG heart rate (bpm)")
ax.set_ylim(-60, 60); ax.set_xlim(38, 122)
ax.grid(alpha=0.3, lw=0.5)
save(fig, "Figure_2")

# ---------------------------------------------------------------- Figure 3: example trajectories
cases = [("GDN0008", "TiltUp"), ("GDN0021", "TiltUp"), ("GDN0001", "Resting")]
fig, axs = plt.subplots(3, 1, figsize=(7.0, 6.6))
for k, (ax, (s, sc)) in enumerate(zip(axs, cases)):
    m = (r["subject"] == s) & (scen == sc)
    o = np.argsort(r["t_center"][m])
    t = r["t_center"][m][o]
    ax.plot(t, y[m][o], color=BLACK, lw=1.8, label="ECG reference")
    ax.plot(t, r["hr_acf"][m][o], color=ORANGE, lw=0.7, label="Pulse-band ACF")
    ax.plot(t, r["hr_hs"][m][o], color=GREEN, lw=0.7, ls="--", label="Heart-sound-envelope ACF")
    ax.plot(t, p[m][o], color=BLUE, lw=1.0, label="Proposed network")
    mae = np.mean(np.abs(p[m] - y[m]))
    mae_c = np.nanmean(np.abs(r["hr_acf"][m] - y[m]))
    ax.set_title(f"({'abc'[k]}) Subject {s[-2:]}, {sc}: MAE network {mae:.2f} bpm, pulse-band ACF {mae_c:.2f} bpm",
                 loc="left")
    ax.set_ylabel("Heart rate (bpm)")
    ax.grid(alpha=0.3, lw=0.5)
axs[-1].set_xlabel("Time (s)")
axs[0].legend(ncol=4, loc="upper center", bbox_to_anchor=(0.5, 1.42), frameon=False)
fig.tight_layout()
save(fig, "Figure_3")

# ---------------------------------------------------------------- Figure 4: coverage
fig, ax = plt.subplots(figsize=(4.5, 3.2))
cov = np.linspace(0.2, 1.0, 41)
for mask, lab, col in [(np.ones_like(y, bool), "All scenarios", BLUE), (scen == "TiltUp", "TiltUp", VERM)]:
    e = np.abs(diff[mask])
    o = np.argsort(-conf[mask])
    ax.plot(cov * 100, [e[o[: int(c * len(o))]].mean() for c in cov], color=col, lw=1.2, label=lab)
ax.set_xlabel("Coverage: windows retained, most confident first (%)")
ax.set_ylabel("MAE (bpm)")
ax.legend(frameon=False)
ax.grid(alpha=0.3, lw=0.5)
save(fig, "Figure_4")
