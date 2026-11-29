"""Diagnose ECG reference problems: per-lead HR series and an ECG snippet."""
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import scipy.io as sio

from dsp import bandpass, ecg_rpeaks

path = Path(sys.argv[1])
m = sio.loadmat(path, squeeze_me=True)
fs = float(m["fs_ecg"])
fig, ax = plt.subplots(3, 1, figsize=(11, 8))
for k, lead in enumerate(["tfm_ecg1", "tfm_ecg2"]):
    x = m[lead]
    r = ecg_rpeaks(x, fs)
    ibi = np.diff(r) / fs
    print(f"{lead}: {len(r)} peaks, IBI median {np.median(ibi):.3f}s, IBI CV {np.std(ibi) / np.mean(ibi):.2f}, "
          f"range {x.min():.2f}..{x.max():.2f} mV, flat {np.mean(np.abs(np.diff(x)) < 1e-9) * 100:.1f}%")
    sl = slice(int(100 * fs), int(110 * fs))
    t = np.arange(sl.start, sl.stop) / fs
    ax[k].plot(t, x[sl], lw=0.6)
    rr = r[(r >= sl.start) & (r < sl.stop)]
    ax[k].plot(rr / fs, x[rr], "rx")
    ax[k].set_title(f"{path.stem} {lead}")
    ax[2].plot(r[1:] / fs, 60 / ibi, ".", ms=2, label=lead)
ax[2].set_ylim(30, 200); ax[2].legend(); ax[2].set_ylabel("instant HR (bpm)")
fig.tight_layout()
out = Path(__file__).resolve().parents[1] / "results" / f"ecgcheck_{path.stem}.png"
fig.savefig(out, dpi=100)
print(out)
