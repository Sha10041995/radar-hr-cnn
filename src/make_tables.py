"""Collect the numbers for the manuscript tables into results/tables.json (Table 1: metrics, Table 2: respiration, Table 3: ablation)."""
import csv
import glob
import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
RES = ROOT / "results"
SCEN = ["Resting", "Valsalva", "Apnea", "TiltUp", "TiltDown", "All"]
out = {}

# Table 1: per-scenario metrics of all methods
rows = list(csv.DictReader(open(RES / "metrics_cnn_all.csv", encoding="utf-8")))
t1 = []
for s in SCEN:
    for r in rows:
        if r["scenario"] == s:
            t1.append([s, r["method"], r["n"], f"{float(r['MAE']):.2f}", f"{float(r['RMSE']):.2f}",
                       f"{float(r['bias']):.2f}", f"{float(r['within5']):.1f}", f"{float(r['r']):.3f}"])
out["table1"] = t1

# Table 2: respiration, non-overlapping 30 s windows (every 15th 10 s window, step 2 s)
rr = {s: [] for s in SCEN[:-1]}
for f in sorted(glob.glob(str(ROOT / "data" / "windows" / "GDN*.npz"))):
    r = np.load(f)
    ok = np.where(np.isfinite(r["rr_ref"]) & np.isfinite(r["rr_radar"]))[0][::15]
    rr[str(r["scenario"])].append(np.c_[r["rr_ref"][ok], r["rr_radar"][ok]])
t2 = []
if all(rr[s] for s in SCEN[:-1]):
    allv = [np.vstack(rr[s]) for s in SCEN[:-1]]
    for s, a in list(zip(SCEN[:-1], allv)) + [("All", np.vstack(allv))]:
        e = a[:, 1] - a[:, 0]
        t2.append([s, str(len(a)), f"{a[:, 0].mean():.1f}", f"{np.abs(e).mean():.2f}", f"{e.mean():.2f}",
                   f"{np.mean(np.abs(e) <= 2) * 100:.1f}"])
else:
    print("Table 2 skipped: data/windows not found (run build_windows.py first)")
out["table2"] = t2

# Table 3: channel ablation (MAE per scenario and overall, plus within +-5 overall)
abl = [("cnn_all", "Ch1 + Ch2 + Ch3 (proposed)"), ("abl_pulse_hs", "Ch1 + Ch2"), ("abl_pulse", "Ch1 (pulse band)"),
       ("abl_hs", "Ch2 (heart-sound envelope)"), ("abl_disp", "Ch3 (displacement)")]
t3 = []
for tag, name in abl:
    p = RES / f"pred_{tag}.npz"
    if not p.exists():
        t3.append([name] + ["pending"] * 7)
        continue
    r = np.load(p)
    e = np.abs(r["pred"] - r["y"])
    row = [name] + [f"{e[r['scenario'] == s].mean():.2f}" for s in SCEN[:-1]] + [f"{e.mean():.2f}",
                                                                                 f"{np.mean(e <= 5) * 100:.1f}"]
    t3.append(row)
out["table3"] = t3
json.dump(out, open(RES / "tables.json", "w", encoding="utf-8"), indent=1)
for k, v in out.items():
    print(k)
    for row in v:
        print("  ", row)
