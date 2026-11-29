"""Block diagram of the processing pipeline (Figure 1)."""
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

ROOT = Path(__file__).resolve().parents[1]
fig, ax = plt.subplots(figsize=(13, 6.2))
ax.set_xlim(0, 13); ax.set_ylim(0, 6.2); ax.axis("off")

C_RADAR, C_FEAT, C_NET, C_REF = "#dbeafe", "#dcfce7", "#fde68a", "#f3e8ff"


def box(x, y, w, h, text, color, fs=9, bold=False):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.03,rounding_size=0.08",
                                fc=color, ec="#334155", lw=1.0))
    ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=fs,
            fontweight="bold" if bold else "normal", wrap=True)


def arrow(x0, y0, x1, y1):
    ax.add_patch(FancyArrowPatch((x0, y0), (x1, y1), arrowstyle="-|>", mutation_scale=12, lw=1.1, color="#334155"))


# radar chain
box(0.1, 4.3, 1.7, 1.2, "24 GHz CW\nSix-Port radar\nI/Q @ 2 kHz", C_RADAR, bold=True)
box(2.2, 4.3, 1.7, 1.2, "I/Q imbalance\ncorrection\n(ellipse fit)", C_RADAR)
box(4.3, 4.3, 1.7, 1.2, "Arctangent\ndemodulation\n→ displacement", C_RADAR)
arrow(1.8, 4.9, 2.2, 4.9); arrow(3.9, 4.9, 4.3, 4.9)

# three feature channels
ys = [5.35, 4.65, 3.95]
labels = ["Ch1: pulse band\n0.75–3 Hz", "Ch2: heart-sound envelope\n16–80 Hz → |Hilbert|", "Ch3: displacement\n0.5–20 Hz"]
for y, lab in zip(ys, labels):
    box(6.5, y - 0.3, 2.2, 0.6, lab, C_FEAT, fs=8)
    arrow(6.0, 4.9, 6.5, y)
box(9.1, 4.0, 1.5, 1.8, "10 s windows\n(2 s step)\n100 Hz\nz-scored\n3 × 1000", C_FEAT, fs=8)
for y in ys:
    arrow(8.7, y, 9.1, 4.9)

# network
box(11.0, 4.0, 1.9, 1.8, "1D residual CNN\n5 blocks, 0.39 M\nparameters\n→ softmax over\n141 HR bins", C_NET, fs=8, bold=False)
arrow(10.6, 4.9, 11.0, 4.9)
box(11.0, 2.2, 1.9, 1.2, "HR estimate\n+ confidence\n(mass around mode)", C_NET, fs=8)
arrow(11.95, 4.0, 11.95, 3.4)

# reference chain
box(0.1, 0.4, 1.7, 1.2, "ECG leads I, II\n(reference device)", C_REF, bold=True)
box(2.2, 0.4, 1.9, 1.2, "R-peak detection\n(per lead)", C_REF)
box(4.5, 0.4, 2.4, 1.2, "Per-window lead selection\n(IBI CV ≤ 0.2,\nleads agree ≤ 5 bpm)", C_REF, fs=8)
box(7.3, 0.4, 2.2, 1.2, "Reference HR\nper window", C_REF)
arrow(1.8, 1.0, 2.2, 1.0); arrow(4.1, 1.0, 4.5, 1.0); arrow(6.9, 1.0, 7.3, 1.0)

# training / evaluation
box(9.9, 0.4, 3.0, 1.2, "Training: Gaussian soft labels (σ = 2 bpm)\n+ label-consistent time-stretch\nEvaluation: 10-fold subject-wise CV", "#e2e8f0", fs=8)
arrow(9.5, 1.0, 9.9, 1.0)
arrow(11.95, 1.6, 11.95, 2.2)

ax.text(0.1, 6.0, "Radar processing", fontsize=10, fontweight="bold", color="#1e3a8a")
ax.text(6.5, 6.0, "Multi-channel input", fontsize=10, fontweight="bold", color="#166534")
ax.text(11.0, 6.0, "Estimator", fontsize=10, fontweight="bold", color="#92400e")
ax.text(0.1, 1.85, "Reference (training labels and evaluation only)", fontsize=10, fontweight="bold", color="#6b21a8")
fig.tight_layout()
for ext in ("png", "pdf"):
    fig.savefig(ROOT / "results" / f"fig1_pipeline.{ext}", dpi=300)
print("ok")
