"""Plot reference vs classical HR estimates for one processed recording (.npz) plus a spectrogram of the pulse band."""
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

name = sys.argv[1]
root = Path(__file__).resolve().parents[1]
r = np.load(root / "data" / "windows" / f"{name}.npz")
t = r["t_center"]
fig, ax = plt.subplots(3, 1, figsize=(11, 9), sharex=True)
ax[0].plot(t, r["hr_ref"], "k", lw=2, label="ECG reference")
for k, lab in [("hr_fft", "pulse FFT"), ("hr_acf", "pulse ACF"), ("hr_hs", "heart-sound env. ACF")]:
    ax[0].plot(t, r[k], lw=0.8, label=lab)
ax[0].set_ylabel("HR (bpm)"); ax[0].legend(fontsize=8); ax[0].set_title(name)
ax[1].plot(t, r["rr_ref"], "k", lw=2, label="impedance RR")
ax[1].plot(t, r["rr_radar"], lw=0.8, label="radar RR")
ax[1].plot(t, 2 * r["rr_radar"], ":", lw=0.8, label="2x radar RR")
ax[1].plot(t, 3 * r["rr_radar"], ":", lw=0.8, label="3x radar RR")
ax[1].set_ylabel("rate (/min)"); ax[1].legend(fontsize=8)
ax[2].plot(t, r["disp_std"], lw=0.8, label="displacement std (mm)")
ax[2].plot(t, r["intervention"], lw=0.8, label="marker p2p (V)")
ax[2].set_xlabel("time (s)"); ax[2].legend(fontsize=8)
fig.tight_layout()
out = root / "results" / f"windows_{name}.png"
fig.savefig(out, dpi=100)
print(out)
