"""Secondary analyses reported in the manuscript, computed from the cross-validated predictions:
time-shift test, confidence/coverage, TiltUp failure statistics and ablation significance.

usage: python analysis_extra.py            (requires results/pred_cnn_all.npz; ablation part uses pred_abl_*.npz if present)
"""
import glob
from pathlib import Path

import numpy as np
from scipy.stats import spearmanr, wilcoxon

ROOT = Path(__file__).resolve().parents[1]
RES = ROOT / "results"
r = np.load(RES / "pred_cnn_all.npz")
y, p, c, sc, subj, t = r["y"], r["pred"], r["conf"], r["scenario"], r["subject"], r["t_center"]
e = np.abs(p - y)

# ---------------------------------------------------------------- time-shift test
print("Time-shift test: MAE between prediction at t and reference at t + s")
for s in (0, 2, 4, 10, 30, 60, 120):
    errs = []
    for key in np.unique(np.char.add(subj.astype(str), sc.astype(str))):
        m = np.char.add(subj.astype(str), sc.astype(str)) == key
        tt, pp, yy = t[m], p[m], y[m]
        ref = dict(zip(np.round(tt, 3), yy))
        for ti, pi in zip(tt, pp):
            v = ref.get(round(ti + s, 3))
            if v is not None:
                errs.append(abs(pi - v))
    print(f"  shift {s:4d} s: MAE {np.mean(errs):.2f} bpm (n={len(errs)})")

# ---------------------------------------------------------------- confidence / coverage
print("\nConfidence vs error: Spearman", spearmanr(c, e))
for name, m in [("All", np.ones_like(y, bool)), ("TiltUp", sc == "TiltUp")]:
    o = np.argsort(-c[m])
    out = []
    for cov in (1.0, 0.9, 0.8, 0.7):
        k = int(round(cov * len(o)))
        s = e[m][o[:k]]
        out.append(f"{cov:.0%}: MAE {s.mean():.2f}, within5 {np.mean(s <= 5) * 100:.1f}%")
    print(f"  {name}: " + " | ".join(out))
th = np.quantile(c, 0.2)
print("  global threshold keeping 80% of all windows:")
for s in np.unique(sc):
    m = sc == s
    k = m & (c >= th)
    print(f"    {s:9s} retained {k.sum() / m.sum() * 100:5.1f}%  MAE {e[k].mean():.2f}")

# ---------------------------------------------------------------- TiltUp failure statistics (window files)
print("\nPer-scenario reference HR, classical estimates below 55 bpm, displacement amplitude")
agg = {}
for f in sorted(glob.glob(str(ROOT / "data" / "windows" / "GDN*.npz"))):
    w = np.load(f)
    s = str(w["scenario"])
    v = np.isfinite(w["hr_ref"])
    a = agg.setdefault(s, {"ref": [], "fft": [], "acf": [], "dstd": []})
    a["ref"].append(w["hr_ref"][v]); a["fft"].append(w["hr_fft"][v]); a["acf"].append(w["hr_acf"][v])
    a["dstd"].append(np.nanmedian(w["disp_std"]))
for s, a in agg.items():
    ref, fft, acf = (np.concatenate(a[k]) for k in ("ref", "fft", "acf"))
    print(f"  {s:9s} ref mean {ref.mean():5.1f} p95 {np.percentile(ref, 95):5.1f} | ref<55 {np.mean(ref < 55) * 100:4.1f}% "
          f"| FFT<55 {np.mean(fft < 55) * 100:4.1f}% ACF<55 {np.nanmean(acf < 55) * 100:4.1f}% "
          f"| median disp std {np.median(a['dstd']):.2f} mm")

# ---------------------------------------------------------------- ablation significance (per-subject MAE)
def per_subject(tag):
    q = np.load(RES / f"pred_{tag}.npz")
    ee = np.abs(q["pred"] - q["y"])
    u = np.unique(q["subject"])
    return u, np.array([ee[q["subject"] == k].mean() for k in u])


u0, full = per_subject("cnn_all")
print("\nAblations vs full model (per-subject MAE, Wilcoxon signed-rank)")
for tag in ("abl_disp", "abl_pulse", "abl_hs", "abl_pulse_hs"):
    if not (RES / f"pred_{tag}.npz").exists():
        print(f"  {tag}: missing")
        continue
    u, b = per_subject(tag)
    assert (u == u0).all()
    print(f"  {tag:13s} median {np.median(b):.2f} vs {np.median(full):.2f}  p = {wilcoxon(full, b).pvalue:.2e}")
