"""Dataset statistics and computational cost of the model (for the manuscript)."""
import glob
import time
from pathlib import Path

import numpy as np
import torch

from train import RadarHRNet

ROOT = Path(__file__).resolve().parents[1]
n_all = n_ok = 0
dur = {}
recs = 0
hr = []
for f in sorted(glob.glob(str(ROOT / "data" / "windows" / "GDN*.npz"))):
    r = np.load(f)
    recs += 1
    n_all += len(r["hr_ref"])
    ok = np.isfinite(r["hr_ref"]) & (r["hr_ref"] >= 40) & (r["hr_ref"] <= 180)
    n_ok += ok.sum()
    hr.append(r["hr_ref"][ok])
    dur[str(r["scenario"])] = dur.get(str(r["scenario"]), 0) + float(r["duration"])
hr = np.concatenate(hr)
print(f"recordings {recs}, windows {n_all}, valid reference {n_ok} ({n_ok / n_all * 100:.1f}%)")
print(f"total duration {sum(dur.values()) / 3600:.2f} h; per scenario (h): " + ", ".join(f"{k} {v / 3600:.2f}" for k, v in dur.items()))
print(f"reference HR: mean {hr.mean():.1f}, sd {hr.std():.1f}, range {hr.min():.1f}-{hr.max():.1f} bpm")

# --- cost
m = RadarHRNet().eval()
params = sum(p.numel() for p in m.parameters())
macs = 0


def hook(mod, inp, out):
    global macs
    if isinstance(mod, torch.nn.Conv1d):
        macs += out.numel() * mod.in_channels // mod.groups * mod.kernel_size[0]
    elif isinstance(mod, torch.nn.Linear):
        macs += mod.in_features * mod.out_features


for mod in m.modules():
    if isinstance(mod, (torch.nn.Conv1d, torch.nn.Linear)):
        mod.register_forward_hook(hook)
x = torch.randn(1, 3, 1000)
with torch.no_grad():
    m(x)
print(f"params {params:,}  MACs/window {macs / 1e6:.1f} M  (FP32 size {params * 4 / 1e6:.2f} MB)")
torch.set_num_threads(1)
with torch.no_grad():
    for _ in range(50):
        m(x)
    t = time.perf_counter()
    for _ in range(500):
        m(x)
    print(f"CPU single-thread latency: {(time.perf_counter() - t) / 500 * 1e3:.2f} ms/window (i7-12650H)")
