"""Metrics, statistics and figures for a prediction file produced by train.py.

usage: python evaluate.py <tag>
"""
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats

ROOT = Path(__file__).resolve().parents[1]
tag = sys.argv[1] if len(sys.argv) > 1 else "cnn_all"
r = np.load(ROOT / "results" / f"pred_{tag}.npz")
y, scen, subj = r["y"], r["scenario"], r["subject"]
median3 = np.nanmedian(np.stack([r["hr_fft"], r["hr_acf"], r["hr_hs"]]), axis=0)
methods = {"Pulse-band FFT": r["hr_fft"], "Pulse-band ACF": r["hr_acf"], "Heart-sound env. ACF": r["hr_hs"],
           "Median of 3 (fusion)": median3, "Proposed CNN": r["pred"]}
SCEN = ["Resting", "Valsalva", "Apnea", "TiltUp", "TiltDown"]


def metrics(p, t):
    ok = np.isfinite(p)
    e = p[ok] - t[ok]
    return dict(n=int(ok.sum()), MAE=np.mean(np.abs(e)), RMSE=np.sqrt(np.mean(e ** 2)), bias=np.mean(e),
                within5=np.mean(np.abs(e) <= 5) * 100, within10=np.mean(np.abs(e) <= 10) * 100,
                r=stats.pearsonr(p[ok], t[ok])[0] if ok.sum() > 2 else np.nan)


rows = []
for s in SCEN + ["All"]:
    m = np.ones(len(y), bool) if s == "All" else scen == s
    for name, p in methods.items():
        rows.append(dict(scenario=s, method=name, **metrics(p[m], y[m])))
df = pd.DataFrame(rows)
pd.set_option("display.width", 160)
print(df.pivot(index="scenario", columns="method", values="MAE").loc[SCEN + ["All"]].round(2).to_string())
print()
print(df[df.scenario == "All"].round(2).to_string(index=False))
df.round(3).to_csv(ROOT / "results" / f"metrics_{tag}.csv", index=False)

# per-subject MAE (unit of analysis for statistics = subject, avoids window pseudo-replication)
ps = []
for s_id in np.unique(subj):
    m = subj == s_id
    ps.append({"subject": s_id, **{n: np.nanmean(np.abs(p[m] - y[m])) for n, p in methods.items()}})
ps = pd.DataFrame(ps).set_index("subject")
print("\nPer-subject MAE (bpm), median [IQR]:")
for c in ps.columns:
    q = ps[c].quantile([0.25, 0.5, 0.75])
    print(f"  {c:22s} {q[0.5]:.2f} [{q[0.25]:.2f}-{q[0.75]:.2f}]")
for c in list(methods)[:-1]:
    w = stats.wilcoxon(ps["Proposed CNN"], ps[c])
    print(f"  Wilcoxon CNN vs {c}: p = {w.pvalue:.2e}")
ps.round(3).to_csv(ROOT / "results" / f"per_subject_{tag}.csv")

# tilt-up per-subject comparison
tu = []
for s_id in np.unique(subj[scen == "TiltUp"]):
    m = (subj == s_id) & (scen == "TiltUp")
    tu.append({n: np.nanmean(np.abs(p[m] - y[m])) for n, p in methods.items()})
tu = pd.DataFrame(tu)
w = stats.wilcoxon(tu["Proposed CNN"], tu["Pulse-band ACF"])
print(f"\nTiltUp ({len(tu)} subjects) Wilcoxon CNN vs Pulse-band ACF: p = {w.pvalue:.2e}")

# ---------------------------------------------------------------- figures
fig, ax = plt.subplots(1, 2, figsize=(12, 4.5))
p, ok = r["pred"], np.isfinite(r["pred"])
mean, diff = (p + y) / 2, p - y
bias, sd = diff.mean(), diff.std()
ax[0].scatter(mean, diff, s=1, alpha=0.15)
for v, ls in [(bias, "-"), (bias + 1.96 * sd, "--"), (bias - 1.96 * sd, "--")]:
    ax[0].axhline(v, color="k", ls=ls, lw=1)
ax[0].set_title(f"(a) Bland–Altman (proposed): bias {bias:.2f}, LoA [{bias - 1.96 * sd:.1f}, {bias + 1.96 * sd:.1f}] bpm")
ax[0].set_xlabel("mean of radar and ECG HR (bpm)"); ax[0].set_ylabel("radar - ECG (bpm)")
ax[0].set_ylim(-60, 60)

# coverage vs error: reject low-confidence windows
conf = r["conf"]
order = np.argsort(-conf)
cov = np.linspace(0.2, 1.0, 41)
mae_c = [np.mean(np.abs(diff[order[: int(c * len(order))]])) for c in cov]
ax[1].plot(cov * 100, mae_c, label="all scenarios")
mt = scen == "TiltUp"
o2 = np.argsort(-conf[mt])
ax[1].plot(cov * 100, [np.mean(np.abs(diff[mt][o2[: int(c * mt.sum())]])) for c in cov], label="TiltUp")
ax[1].set_xlabel("coverage: windows kept, most confident first (%)"); ax[1].set_ylabel("MAE (bpm)")
ax[1].set_title("(b) Confidence-based rejection"); ax[1].legend(); ax[1].grid(alpha=0.3)
fig.tight_layout()
fig.savefig(ROOT / "results" / f"fig_eval_{tag}.png", dpi=300)

fig, ax = plt.subplots(figsize=(10, 4))
piv = df[df.scenario != "All"].pivot(index="scenario", columns="method", values="MAE").loc[SCEN]
piv[list(methods)].plot.bar(ax=ax, rot=0)
ax.set_ylabel("MAE (bpm)"); ax.set_title("Heart-rate error per scenario (subject-wise cross-validation)")
ax.grid(axis="y", alpha=0.3)
fig.tight_layout()
fig.savefig(ROOT / "results" / f"fig_scenarios_{tag}.png", dpi=300)
print("\nfigures saved")
