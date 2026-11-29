"""Signal processing for 24 GHz CW radar vital-sign data (Schellenberger et al., Sci Data 2020).

Pipeline: I/Q ellipse correction -> arctangent demodulation -> displacement (mm)
          -> respiration / heartbeat bands -> rate estimation.
Reference: ECG R-peaks -> heart rate.
"""
from __future__ import annotations

import numpy as np
from scipy import signal

C = 299_792_458.0
F_RADAR = 24e9
WAVELENGTH_MM = C / F_RADAR * 1e3  # ~12.49 mm


# ---------------------------------------------------------------- I/Q correction
def fit_ellipse(x: np.ndarray, y: np.ndarray) -> np.ndarray:
    """Direct least-squares ellipse fit (Fitzgibbon, Pilu & Fisher 1999), numerically stable form
    (Halir & Flusser 1998). Returns conic coefficients a,b,c,d,e,f of
    a x^2 + b xy + c y^2 + d x + e y + f = 0."""
    D1 = np.column_stack([x * x, x * y, y * y])
    D2 = np.column_stack([x, y, np.ones_like(x)])
    S1, S2, S3 = D1.T @ D1, D1.T @ D2, D2.T @ D2
    T = -np.linalg.solve(S3, S2.T)
    M = S1 + S2 @ T
    M = np.array([M[2] / 2, -M[1], M[0] / 2])
    _, evec = np.linalg.eig(M)
    evec = np.real(evec)
    cond = 4 * evec[0] * evec[2] - evec[1] ** 2
    a1 = evec[:, cond > 0][:, 0]
    return np.concatenate([a1, T @ a1])


def ellipse_params(coef: np.ndarray) -> tuple[float, float, float, float, float]:
    """Conic coefficients -> centre (x0, y0), semi-axes (ax, ay along rotated axes) and rotation theta."""
    a, b, c, d, e, f = coef
    den = b * b - 4 * a * c
    x0 = (2 * c * d - b * e) / den
    y0 = (2 * a * e - b * d) / den
    num = 2 * (a * e * e + c * d * d - b * d * e + den * f)
    root = np.sqrt((a - c) ** 2 + b * b)
    ax = -np.sqrt(num * (a + c + root)) / den
    ay = -np.sqrt(num * (a + c - root)) / den
    theta = 0.5 * np.arctan2(-b, c - a)
    return x0, y0, ax, ay, theta


def correct_iq(i: np.ndarray, q: np.ndarray, max_points: int = 200_000) -> tuple[np.ndarray, np.ndarray]:
    """Remove DC offset, gain and phase imbalance by mapping the fitted ellipse onto a circle."""
    step = max(1, len(i) // max_points)
    xs, ys = i[::step].astype(float), q[::step].astype(float)
    sx, sy = np.std(xs) or 1.0, np.std(ys) or 1.0
    mx, my = np.mean(xs), np.mean(ys)
    coef = fit_ellipse((xs - mx) / sx, (ys - my) / sy)
    x0, y0, ax, ay, th = ellipse_params(coef)
    u = (i - mx) / sx - x0
    v = (q - my) / sy - y0
    ur = u * np.cos(th) + v * np.sin(th)
    vr = -u * np.sin(th) + v * np.cos(th)
    return ur / abs(ax), vr / abs(ay)


def demodulate(i: np.ndarray, q: np.ndarray, correct: bool = True) -> np.ndarray:
    """Arctangent demodulation with phase unwrapping -> chest displacement in mm."""
    if correct:
        i, q = correct_iq(i, q)
    phase = np.unwrap(np.arctan2(q, i))
    return phase / (2 * np.pi) * WAVELENGTH_MM / 2


# ---------------------------------------------------------------- filtering
def bandpass(x: np.ndarray, fs: float, lo: float, hi: float, order: int = 4) -> np.ndarray:
    sos = signal.butter(order, [lo, hi], btype="bandpass", fs=fs, output="sos")
    return signal.sosfiltfilt(sos, x)


def resample(x: np.ndarray, fs_in: float, fs_out: float) -> np.ndarray:
    from math import gcd

    a, b = int(round(fs_out)), int(round(fs_in))
    g = gcd(a, b)
    return signal.resample_poly(x, a // g, b // g)


# ---------------------------------------------------------------- reference: ECG
def ecg_rpeaks(ecg: np.ndarray, fs: float) -> np.ndarray:
    """Simple robust R-peak detector: band-pass 5-25 Hz, squared derivative energy,
    adaptive threshold, refractory 0.3 s, refined to the local ECG maximum.
    NaN samples are interpolated; a lead that is mostly NaN yields no peaks."""
    ecg = np.asarray(ecg, dtype=float)
    bad = ~np.isfinite(ecg)
    if bad.mean() > 0.5:
        return np.array([], dtype=int)
    if bad.any():
        idx = np.arange(len(ecg))
        ecg = ecg.copy()
        ecg[bad] = np.interp(idx[bad], idx[~bad], ecg[~bad])
    x = bandpass(ecg, fs, 5, 25, order=3)
    # polarity: R-peaks should be the dominant positive deflection
    if np.percentile(x, 99.5) < -np.percentile(x, 0.5):
        x = -x
    e = np.gradient(x) ** 2
    w = max(1, int(0.12 * fs))
    env = np.convolve(e, np.ones(w) / w, mode="same")
    thr = 0.3 * np.percentile(env, 98)
    pk, _ = signal.find_peaks(env, height=thr, distance=int(0.3 * fs))
    r = int(0.06 * fs)
    refined = [max(0, p - r) + int(np.argmax(x[max(0, p - r) : p + r])) for p in pk]
    return np.unique(np.array(refined, dtype=int))


def lead_window_quality(peaks_s: np.ndarray, t0: float, t1: float) -> tuple[float, float]:
    """(HR bpm, IBI coefficient of variation) for one lead in one window; NaN if unusable.
    T-wave double detections and missed beats inflate the CV, so a low CV indicates a clean lead."""
    p = peaks_s[(peaks_s >= t0) & (peaks_s < t1)]
    if len(p) < 4:
        return np.nan, np.nan
    ibi = np.diff(p)
    if np.any(ibi < 0.33) or np.any(ibi > 2.0):
        return np.nan, np.nan
    return 60.0 / np.mean(ibi), float(np.std(ibi) / np.mean(ibi))


def reference_hr(leads: list[np.ndarray], t0: float, t1: float, max_cv: float = 0.2, max_diff: float = 5.0) -> float:
    """Reference HR from the cleanest ECG lead; NaN if no lead is clean or clean leads disagree."""
    good = [(cv, hr) for hr, cv in (lead_window_quality(p, t0, t1) for p in leads) if np.isfinite(hr) and cv <= max_cv]
    if not good:
        return np.nan
    hrs = [hr for _, hr in good]
    if max(hrs) - min(hrs) > max_diff:
        return np.nan
    return min(good)[1]


def rate_from_peaks(peaks_s: np.ndarray, t0: float, t1: float, min_ibi=0.33, max_ibi=2.0) -> float:
    """Mean heart rate (bpm) from beats inside [t0, t1); implausible intervals are discarded."""
    p = peaks_s[(peaks_s >= t0) & (peaks_s < t1)]
    if len(p) < 3:
        return np.nan
    ibi = np.diff(p)
    ibi = ibi[(ibi > min_ibi) & (ibi < max_ibi)]
    return 60.0 / np.median(ibi) if len(ibi) >= 2 else np.nan


# ---------------------------------------------------------------- classical radar estimators
def spectral_peak_rate(x: np.ndarray, fs: float, lo: float, hi: float, nfft_factor: int = 8) -> float:
    """Dominant frequency (per minute) in [lo, hi] Hz of a windowed segment."""
    x = signal.detrend(x) * np.hanning(len(x))
    n = int(2 ** np.ceil(np.log2(len(x) * nfft_factor)))
    spec = np.abs(np.fft.rfft(x, n))
    f = np.fft.rfftfreq(n, 1 / fs)
    m = (f >= lo) & (f <= hi)
    return 60.0 * f[m][np.argmax(spec[m])]


def autocorr_rate(x: np.ndarray, fs: float, lo: float, hi: float) -> float:
    """Rate from the first dominant autocorrelation peak inside the plausible lag range."""
    x = x - x.mean()
    ac = signal.correlate(x, x, mode="full", method="fft")[len(x) - 1 :]
    ac /= ac[0] + 1e-12
    lag_min, lag_max = int(fs / hi), int(fs / lo)
    seg = ac[lag_min:lag_max]
    if len(seg) < 3:
        return np.nan
    pk, prop = signal.find_peaks(seg, height=0)
    if len(pk) == 0:
        return np.nan
    best = pk[np.argmax(prop["peak_heights"])]
    return 60.0 * fs / (lag_min + best)


def heart_sound_envelope(disp: np.ndarray, fs: float, lo: float = 16, hi: float = 80, fs_out: float = 100) -> np.ndarray:
    """Envelope of the heart-sound band of the radar displacement, resampled to fs_out."""
    hs = bandpass(disp, fs, lo, hi)
    env = np.abs(signal.hilbert(hs))
    env = bandpass(env, fs, 0.5, 8, order=2)
    return resample(env, fs, fs_out)
