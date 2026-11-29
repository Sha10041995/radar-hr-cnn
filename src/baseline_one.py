"""Baseline on one recording: radar demodulation, classical HR/RR estimators vs ECG / impedance references.

usage: python baseline_one.py <path-to-.mat> [window_s]
"""
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import scipy.io as sio

from dsp import (autocorr_rate, bandpass, correct_iq, demodulate, ecg_rpeaks, heart_sound_envelope,
                 rate_from_peaks, resample, spectral_peak_rate)

path = Path(sys.argv[1])
WIN = float(sys.argv[2]) if len(sys.argv) > 2 else 10.0
STEP = 2.0
out = Path(__file__).resolve().parents[1] / "results"
out.mkdir(exist_ok=True)

m = sio.loadmat(path, squeeze_me=True)
fs = float(m["fs_radar"])
fs_ecg = float(m["fs_ecg"])
fs_z = float(m["fs_z0"])
subj, scen = m["measurement_info"][2], m["measurement_info"][1]
print(f"{subj} {scen}: {len(m['radar_i']) / fs:.0f} s")

# --- radar -> displacement (mm), decimate to 100 Hz for the cardio/resp bands
disp = demodulate(m["radar_i"], m["radar_q"])
FS_LO = 100.0
disp_lo = resample(disp, fs, FS_LO)
resp = bandpass(disp_lo, FS_LO, 0.08, 0.7, order=2)
pulse = bandpass(disp_lo, FS_LO, 0.75, 3.0, order=4)
hs_env = heart_sound_envelope(disp, fs, fs_out=FS_LO)

# --- references
rp = ecg_rpeaks(m["tfm_ecg2"], fs_ecg) / fs_ecg
z = bandpass(m["tfm_z0"], fs_z, 0.08, 0.7, order=2)

T = len(disp_lo) / FS_LO
rows = []
for t0 in np.arange(0, T - WIN, STEP):
    a, b = int(t0 * FS_LO), int((t0 + WIN) * FS_LO)
    ref = rate_from_peaks(rp, t0, t0 + WIN)
    rows.append((t0 + WIN / 2, ref,
                 spectral_peak_rate(pulse[a:b], FS_LO, 0.75, 3.0),
                 autocorr_rate(pulse[a:b], FS_LO, 0.75, 3.0),
                 autocorr_rate(hs_env[a:b], FS_LO, 0.75, 3.0)))
R = np.array(rows)
names = ["Pulse band FFT", "Pulse band ACF", "Heart-sound envelope ACF"]
ok = ~np.isnan(R).any(axis=1)
print(f"windows: {len(R)} ({ok.sum()} valid), ECG HR {np.nanmean(R[:, 1]):.1f} ± {np.nanstd(R[:, 1]):.1f} bpm")
for k, n in enumerate(names):
    e = R[ok, 2 + k] - R[ok, 1]
    print(f"  {n:26s} MAE {np.mean(np.abs(e)):5.2f} bpm | RMSE {np.sqrt(np.mean(e**2)):5.2f} | within 5 bpm {np.mean(np.abs(e) < 5) * 100:5.1f}%")

# respiration rate: 30 s windows
RW = 30.0
rr = []
for t0 in np.arange(0, T - RW, 5.0):
    a, b = int(t0 * FS_LO), int((t0 + RW) * FS_LO)
    za, zb = int(t0 * fs_z), int((t0 + RW) * fs_z)
    rr.append((spectral_peak_rate(z[za:zb], fs_z, 0.08, 0.7), spectral_peak_rate(resp[a:b], FS_LO, 0.08, 0.7)))
rr = np.array(rr)
e = rr[:, 1] - rr[:, 0]
print(f"respiration: ref {rr[:, 0].mean():.1f} /min, radar MAE {np.mean(np.abs(e)):.2f} /min")

# --- figure
fig, ax = plt.subplots(4, 1, figsize=(11, 11))
ci, cq = correct_iq(m["radar_i"][::20], m["radar_q"][::20])
ax[0].plot(m["radar_i"][::200], m["radar_q"][::200], ".", ms=1, label="raw I/Q")
ax[0].set_title(f"{subj} {scen}: raw I/Q constellation (decimated)")
ax[0].set_xlabel("I (mV)"); ax[0].set_ylabel("Q (mV)"); ax[0].axis("equal")
tt = np.arange(len(disp_lo)) / FS_LO
sl = slice(int(60 * FS_LO), int(90 * FS_LO))
ax[1].plot(tt[sl], disp_lo[sl] - disp_lo[sl].mean(), lw=0.8)
ax[1].set_title("Chest displacement from radar (60-90 s)"); ax[1].set_ylabel("mm")
ax[2].plot(tt[sl], pulse[sl] / np.std(pulse[sl]), lw=0.8, label="radar pulse band 0.75-3 Hz")
ecg_s = m["tfm_ecg2"][int(60 * fs_ecg):int(90 * fs_ecg):20]
ax[2].plot(np.linspace(60, 90, len(ecg_s)), ecg_s / np.std(ecg_s) - 5, lw=0.6, label="ECG lead II (offset)")
ax[2].legend(loc="upper right"); ax[2].set_xlabel("time (s)")
ax[3].plot(R[:, 0], R[:, 1], "k", lw=2, label="ECG reference")
for k, n in enumerate(names):
    ax[3].plot(R[:, 0], R[:, 2 + k], lw=0.8, label=n)
ax[3].set_ylabel("HR (bpm)"); ax[3].set_xlabel("time (s)"); ax[3].legend(fontsize=8)
ax[3].set_title(f"Heart rate, {WIN:.0f} s windows")
fig.tight_layout()
fn = out / f"baseline_{subj}_{scen}.png"
fig.savefig(fn, dpi=110)
print("figure:", fn)
