"""Sanity check of the DSP chain on a synthetic radar signal with known ground truth."""
import numpy as np

from dsp import WAVELENGTH_MM, autocorr_rate, bandpass, demodulate, spectral_peak_rate

rng = np.random.default_rng(0)
fs = 2000
t = np.arange(0, 60, 1 / fs)
resp_hz, heart_hz = 0.25, 1.2  # 15 /min, 72 bpm
disp = 4.0 * np.sin(2 * np.pi * resp_hz * t) + 0.15 * np.sin(2 * np.pi * heart_hz * t)  # mm
phi = 4 * np.pi * disp / WAVELENGTH_MM + 0.7
# hardware imbalance: offsets, gain error, phase error, noise
i = 0.3 + 1.0 * np.cos(phi) + 0.01 * rng.standard_normal(t.size)
q = -0.2 + 0.7 * np.sin(phi + 0.25) + 0.01 * rng.standard_normal(t.size)

rec = demodulate(i, q)
rec -= rec.mean()
raw = demodulate(i, q, correct=False)
raw -= raw.mean()
truth = disp - disp.mean()
err = lambda x: np.sqrt(np.mean((x - truth) ** 2))
print(f"displacement RMSE: corrected {err(rec):.3f} mm | uncorrected {err(raw):.3f} mm")

resp = bandpass(rec, fs, 0.1, 0.6, order=2)
heart = bandpass(rec, fs, 0.8, 3.0)
print(f"respiration {spectral_peak_rate(resp, fs, 0.1, 0.6):.1f} /min (truth 15)")
print(f"heart (FFT) {spectral_peak_rate(heart, fs, 0.8, 3.0):.1f} bpm (truth 72)")
print(f"heart (ACF) {autocorr_rate(heart[::20], fs / 20, 0.8, 3.0):.1f} bpm (truth 72)")
