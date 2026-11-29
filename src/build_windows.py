"""Turn every recording into 10 s windows with:
  - ECG reference HR (two leads must agree), impedance reference respiration rate
  - classical radar HR estimates (pulse-band FFT, pulse-band ACF, heart-sound-envelope ACF)
  - network inputs at 100 Hz: [pulse band, heart-sound envelope, high-passed displacement]
Saves one .npz per recording into data/windows/.

usage: python build_windows.py <extracted-root> [--force]
"""
import sys
import time
from pathlib import Path

import numpy as np
import scipy.io as sio

from dsp import (autocorr_rate, bandpass, demodulate, ecg_rpeaks, heart_sound_envelope, lead_window_quality,
                 reference_hr, resample, spectral_peak_rate)

WIN, STEP, FS_LO = 10.0, 2.0, 100.0
RESP_WIN = 30.0
HR_LO, HR_HI = 0.75, 3.0  # 45-180 bpm
RR_LO, RR_HI = 0.08, 0.7  # 4.8-42 /min


def zscore(x):
    s = x.std()
    return (x - x.mean()) / (s if s > 1e-9 else 1.0)


def process(path: Path) -> dict:
    m = sio.loadmat(path, squeeze_me=True)
    fs, fs_ecg, fs_z = float(m["fs_radar"]), float(m["fs_ecg"]), float(m["fs_z0"])
    fs_int = float(m["fs_intervention"])
    subj, scen = str(m["measurement_info"][2]), str(m["measurement_info"][1])

    disp = demodulate(m["radar_i"], m["radar_q"])
    d = resample(disp, fs, FS_LO)
    pulse = bandpass(d, FS_LO, HR_LO, HR_HI)
    resp = bandpass(d, FS_LO, RR_LO, RR_HI, order=2)
    hs = heart_sound_envelope(disp, fs, fs_out=FS_LO)
    hp = bandpass(d, FS_LO, 0.5, 20.0, order=2)
    n = min(len(d), len(hs))
    T = n / FS_LO

    r1 = ecg_rpeaks(m["tfm_ecg1"], fs_ecg) / fs_ecg
    r2 = ecg_rpeaks(m["tfm_ecg2"], fs_ecg) / fs_ecg
    z = bandpass(m["tfm_z0"], fs_z, RR_LO, RR_HI, order=2)
    inter = m["tfm_intervention"]

    L = int(WIN * FS_LO)
    t0s = np.arange(0, T - WIN, STEP)
    X = np.zeros((len(t0s), 3, L), np.float32)
    cols = {k: np.full(len(t0s), np.nan) for k in
            ["t_center", "hr_ref", "hr_ref1", "hr_ref2", "hr_fft", "hr_acf", "hr_hs", "rr_ref", "rr_radar",
             "disp_std", "intervention"]}
    for w, t0 in enumerate(t0s):
        a, b = int(t0 * FS_LO), int(t0 * FS_LO) + L
        X[w, 0], X[w, 1], X[w, 2] = zscore(pulse[a:b]), zscore(hs[a:b]), zscore(hp[a:b])
        cols["t_center"][w] = t0 + WIN / 2
        cols["hr_ref1"][w] = lead_window_quality(r1, t0, t0 + WIN)[0]
        cols["hr_ref2"][w] = lead_window_quality(r2, t0, t0 + WIN)[0]
        # cleanest lead; window dropped if no clean lead or clean leads disagree
        cols["hr_ref"][w] = reference_hr([r1, r2], t0, t0 + WIN)
        cols["hr_fft"][w] = spectral_peak_rate(pulse[a:b], FS_LO, HR_LO, HR_HI)
        cols["hr_acf"][w] = autocorr_rate(pulse[a:b], FS_LO, HR_LO, HR_HI)
        cols["hr_hs"][w] = autocorr_rate(hs[a:b], FS_LO, HR_LO, HR_HI)
        cols["disp_std"][w] = np.std(d[a:b])
        ia, ib = int(t0 * fs_int), int((t0 + WIN) * fs_int)
        cols["intervention"][w] = np.ptp(inter[ia:ib])
        # respiration over a longer window centred on this one
        ra = t0 + WIN / 2 - RESP_WIN / 2
        if ra >= 0 and ra + RESP_WIN <= T:
            pa, pb = int(ra * FS_LO), int((ra + RESP_WIN) * FS_LO)
            za, zb = int(ra * fs_z), int((ra + RESP_WIN) * fs_z)
            cols["rr_ref"][w] = spectral_peak_rate(z[za:zb], fs_z, RR_LO, RR_HI)
            cols["rr_radar"][w] = spectral_peak_rate(resp[pa:pb], FS_LO, RR_LO, RR_HI)
    return dict(X=X, subject=subj, scenario=scen, duration=T, **cols)


if __name__ == "__main__":
    root = Path(sys.argv[1])
    force = "--force" in sys.argv
    out = Path(__file__).resolve().parents[1] / "data" / "windows"
    out.mkdir(parents=True, exist_ok=True)
    for f in sorted(root.rglob("GDN*.mat")):
        dst = out / (f.stem + ".npz")
        if dst.exists() and not force:
            continue
        t = time.time()
        r = process(f)
        np.savez_compressed(dst, **r)
        ok = ~np.isnan(r["hr_ref"])
        mae = np.nanmean(np.abs(r["hr_acf"][ok] - r["hr_ref"][ok]))
        print(f"{f.stem:28s} {r['duration']:6.0f}s  win {len(ok):4d} (ref ok {ok.mean() * 100:5.1f}%)  "
              f"ACF MAE {mae:6.2f} bpm  [{time.time() - t:4.1f}s]", flush=True)
