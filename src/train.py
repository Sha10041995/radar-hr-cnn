"""Subject-wise cross-validated training of a lightweight 1D CNN that predicts a heart-rate distribution
from 10 s radar windows. Classical estimators are evaluated on exactly the same windows.

usage: python train.py [--channels 0,1,2] [--folds 10] [--epochs 30] [--tag name]
"""
import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[1]
HR_MIN, HR_MAX = 40.0, 180.0
BINS = torch.arange(HR_MIN, HR_MAX + 1.0)  # 1 bpm bins
SIGMA = 2.0  # soft-label width (bpm)


# ------------------------------------------------------------------ data
def load_all():
    X, y, subj, scen, extra = [], [], [], [], {k: [] for k in ["hr_fft", "hr_acf", "hr_hs", "t_center"]}
    for f in sorted((ROOT / "data" / "windows").glob("GDN*.npz")):
        r = np.load(f)
        ok = np.isfinite(r["hr_ref"]) & (r["hr_ref"] >= HR_MIN) & (r["hr_ref"] <= HR_MAX)
        X.append(r["X"][ok]); y.append(r["hr_ref"][ok])
        # subject ID from the file name: measurement_info contains a typo for subject 6 ("GND0006")
        subj += [f.stem.split("_")[0]] * int(ok.sum()); scen += [str(r["scenario"])] * int(ok.sum())
        for k in extra:
            extra[k].append(r[k][ok])
    return (np.concatenate(X), np.concatenate(y).astype(np.float32), np.array(subj), np.array(scen),
            {k: np.concatenate(v) for k, v in extra.items()})


def soft_labels(hr: torch.Tensor) -> torch.Tensor:
    d = BINS.to(hr.device)[None, :] - hr[:, None]
    p = torch.exp(-0.5 * (d / SIGMA) ** 2)
    return p / p.sum(1, keepdim=True)


def augment(x: torch.Tensor, hr: torch.Tensor):
    """Time-stretch (label-consistent), amplitude scaling, polarity flip and noise."""
    B, C, L = x.shape
    f = torch.empty(B, device=x.device).uniform_(0.85, 1.15)
    f = torch.where((hr * f >= HR_MIN + 3) & (hr * f <= HR_MAX - 3), f, torch.ones_like(f))
    # y(t) = x(t*f): sample positions t*f, reflect at the edge
    pos = torch.arange(L, device=x.device)[None, :] * f[:, None]
    pos = torch.where(pos > L - 1, 2 * (L - 1) - pos, pos).clamp(0, L - 1)
    grid = (pos / (L - 1) * 2 - 1)[:, None, :, None]  # (B,1,L,1)
    grid = torch.cat([torch.zeros_like(grid), grid], dim=-1)  # x-coord unused (width 1)
    xs = F.grid_sample(x[:, :, :, None], grid.transpose(1, 2).reshape(B, L, 1, 2), align_corners=True).squeeze(-1)
    xs = xs * torch.empty(B, C, 1, device=x.device).uniform_(0.7, 1.3)
    flip = (torch.rand(B, 1, 1, device=x.device) < 0.5).float() * 2 - 1
    xs = xs * flip + 0.05 * torch.randn_like(xs)
    return xs, hr * f


# ------------------------------------------------------------------ model
class Block(nn.Module):
    def __init__(self, cin, cout, k, stride):
        super().__init__()
        self.c1 = nn.Conv1d(cin, cout, k, stride, k // 2, bias=False)
        self.b1 = nn.BatchNorm1d(cout)
        self.c2 = nn.Conv1d(cout, cout, k, 1, k // 2, bias=False)
        self.b2 = nn.BatchNorm1d(cout)
        self.skip = nn.Sequential(nn.Conv1d(cin, cout, 1, stride, bias=False), nn.BatchNorm1d(cout)) \
            if (cin != cout or stride != 1) else nn.Identity()

    def forward(self, x):
        h = F.gelu(self.b1(self.c1(x)))
        return F.gelu(self.b2(self.c2(h)) + self.skip(x))


class RadarHRNet(nn.Module):
    """Small residual 1D CNN; output = logits over 1 bpm HR bins."""

    def __init__(self, cin=3, w=32, nbins=len(BINS)):
        super().__init__()
        self.stem = nn.Sequential(nn.Conv1d(cin, w, 7, 1, 3, bias=False), nn.BatchNorm1d(w), nn.GELU())
        self.body = nn.Sequential(Block(w, w, 7, 2), Block(w, 2 * w, 7, 2), Block(2 * w, 2 * w, 5, 2),
                                  Block(2 * w, 4 * w, 5, 2), Block(4 * w, 4 * w, 3, 2))
        self.head = nn.Sequential(nn.Dropout(0.2), nn.Linear(8 * w, nbins))

    def forward(self, x):
        h = self.body(self.stem(x))
        h = torch.cat([h.mean(-1), h.amax(-1)], dim=1)
        return self.head(h)


def decode(logits: torch.Tensor):
    """HR = probability-weighted mean of bins within ±5 bpm of the mode; confidence = mass in that range."""
    p = logits.softmax(1)
    b = BINS.to(p.device)
    mode = b[p.argmax(1)]
    near = ((b[None, :] - mode[:, None]).abs() <= 5).float()
    pn = p * near
    hr = (pn * b[None, :]).sum(1) / pn.sum(1)
    return hr, pn.sum(1)


# ------------------------------------------------------------------ training
def run_fold(Xtr, ytr, Xte, args, dev):
    torch.manual_seed(args.seed)
    model = RadarHRNet(cin=Xtr.shape[1], w=args.width).to(dev)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-3)
    steps = args.epochs * int(np.ceil(len(Xtr) / args.bs))
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=args.lr, total_steps=steps)
    Xtr_t, ytr_t = torch.from_numpy(Xtr).to(dev), torch.from_numpy(ytr).to(dev)
    scaler = torch.amp.GradScaler(enabled=dev == "cuda")
    model.train()
    for ep in range(args.epochs):
        perm = torch.randperm(len(Xtr_t), device=dev)
        for i in range(0, len(perm), args.bs):
            idx = perm[i:i + args.bs]
            xb, yb = augment(Xtr_t[idx], ytr_t[idx])
            with torch.autocast(device_type=dev, dtype=torch.float16, enabled=dev == "cuda"):
                logits = model(xb)
            loss = F.cross_entropy(logits.float(), soft_labels(yb))
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.step(opt); scaler.update(); sched.step()
    model.eval()
    hr, conf = [], []
    with torch.no_grad():
        for i in range(0, len(Xte), 1024):
            h, c = decode(model(torch.from_numpy(Xte[i:i + 1024]).to(dev)).float())
            hr.append(h.cpu()); conf.append(c.cpu())
    return torch.cat(hr).numpy(), torch.cat(conf).numpy(), sum(p.numel() for p in model.parameters())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--channels", default="0,1,2")
    ap.add_argument("--folds", type=int, default=10)
    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--bs", type=int, default=256)
    ap.add_argument("--lr", type=float, default=3e-3)
    ap.add_argument("--width", type=int, default=32)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--tag", default="cnn_all")
    ap.add_argument("--shuffle-labels", action="store_true", help="negative control: permute training labels")
    ap.add_argument("--max-folds", type=int, default=0, help="run only the first N folds (0 = all)")
    args = ap.parse_args()
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    torch.backends.cudnn.benchmark = True
    ch = [int(c) for c in args.channels.split(",")]

    X, y, subj, scen, extra = load_all()
    X = np.ascontiguousarray(X[:, ch])
    subjects = np.array(sorted(set(subj)))
    rng = np.random.default_rng(42)
    folds = np.array_split(rng.permutation(subjects), args.folds)
    print(f"{len(y)} windows, {len(subjects)} subjects, {args.folds} subject-wise folds, device {dev}", flush=True)

    pred, conf, fold_id = np.full(len(y), np.nan), np.full(len(y), np.nan), np.full(len(y), -1)
    ckdir = ROOT / "results" / f"folds_{args.tag}"
    ckdir.mkdir(parents=True, exist_ok=True)
    for k, test_s in enumerate(folds):
        te = np.isin(subj, test_s)
        ck = ckdir / f"fold{k}.npz"
        if ck.exists():  # resume: fold already done
            d = np.load(ck)
            assert list(d["test"]) == list(test_s), "fold split changed"
            pred[te], conf[te], fold_id[te], nparam = d["pred"], d["conf"], k, int(d["nparam"])
            print(f"fold {k}: loaded", flush=True)
            continue
        if args.max_folds and k >= args.max_folds:
            break
        t = time.time()
        ytr = y[~te]
        if args.shuffle_labels:
            ytr = np.random.default_rng(k).permutation(ytr)
        p, c, nparam = run_fold(X[~te], ytr, X[te], args, dev)
        np.savez(ck, pred=p, conf=c, test=np.array(test_s), nparam=nparam)
        pred[te], conf[te], fold_id[te] = p, c, k
        mae = np.mean(np.abs(p - y[te]))
        print(f"fold {k}: test {list(test_s)} MAE {mae:.2f} bpm [{time.time() - t:.0f}s]", flush=True)

    out = ROOT / "results" / f"pred_{args.tag}.npz"
    np.savez(out, y=y, pred=pred, conf=conf, fold=fold_id, subject=subj, scenario=scen, **extra)
    (ROOT / "results" / f"pred_{args.tag}.json").write_text(json.dumps(vars(args) | {"params": nparam}, indent=1))
    print(f"params: {nparam:,}  saved {out}")
    done = np.isfinite(pred)
    print(f"overall CNN MAE on evaluated folds: {np.mean(np.abs(pred[done] - y[done])):.2f} bpm "
          f"(label std {y[done].std():.2f})")
    for s in ["Resting", "Valsalva", "Apnea", "TiltUp", "TiltDown"]:
        m = (scen == s) & done
        print(f"  {s:9s} n={m.sum():5d}  CNN {np.mean(np.abs(pred[m] - y[m])):5.2f} | "
              + " | ".join(f"{k} {np.nanmean(np.abs(extra[k][m] - y[m])):5.2f}" for k in ["hr_fft", "hr_acf", "hr_hs"]))


if __name__ == "__main__":
    main()
