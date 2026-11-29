"""Example HR trajectories (ECG vs classical vs CNN) for selected recordings, from cross-validated predictions."""
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
tag = sys.argv[1] if len(sys.argv) > 1 else "cnn_all"
cases = [("GDN0008", "TiltUp"), ("GDN0021", "TiltUp"), ("GDN0001", "Resting")]
r = np.load(ROOT / "results" / f"pred_{tag}.npz")
fig, axs = plt.subplots(len(cases), 1, figsize=(10, 3.0 * len(cases)), sharex=False)
for ax, (s, sc) in zip(axs, cases):
    m = (r["subject"] == s) & (r["scenario"] == sc)
    o = np.argsort(r["t_center"][m])
    t = r["t_center"][m][o]
    ax.plot(t, r["y"][m][o], "k", lw=2.2, label="ECG reference")
    ax.plot(t, r["hr_acf"][m][o], color="tab:orange", lw=0.8, alpha=0.8, label="Pulse-band ACF")
    ax.plot(t, r["hr_hs"][m][o], color="tab:green", lw=0.8, alpha=0.8, label="Heart-sound env. ACF")
    ax.plot(t, r["pred"][m][o], color="tab:blue", lw=1.4, label="Proposed CNN")
    mae = np.mean(np.abs(r["pred"][m] - r["y"][m]))
    mae_c = np.nanmean(np.abs(r["hr_acf"][m] - r["y"][m]))
    ax.set_title(f"{s} – {sc}   (MAE: CNN {mae:.2f} bpm, pulse-band ACF {mae_c:.2f} bpm)", fontsize=10)
    ax.set_ylabel("HR (bpm)")
    ax.grid(alpha=0.3)
axs[-1].set_xlabel("time (s)")
axs[0].legend(ncol=4, fontsize=8, loc="lower right")
fig.tight_layout()
out = ROOT / "results" / f"fig_examples_{tag}.png"
fig.savefig(out, dpi=300)
print(out)
