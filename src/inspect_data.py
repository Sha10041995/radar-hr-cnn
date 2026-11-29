"""Print the structure of the extracted dataset: folders, files, variables, shapes, sampling rates."""
import sys
from pathlib import Path

import numpy as np
import scipy.io as sio

root = Path(sys.argv[1])
subjects = sorted(p for p in root.rglob("GDN*") if p.is_dir())
print(f"subject folders: {len(subjects)}")
files = sorted(root.rglob("*.mat"))
print(f"mat files: {len(files)}")
for f in files[:6]:
    print(" ", f.relative_to(root))

f = files[0]
print(f"\n=== {f.name} ===")
try:
    m = sio.loadmat(f, squeeze_me=True, struct_as_record=False)
    for k, v in m.items():
        if k.startswith("__"):
            continue
        if isinstance(v, np.ndarray):
            desc = f"array {v.dtype} {v.shape}"
            if v.size == 1 or (v.ndim == 0):
                desc += f" = {v}"
            elif v.dtype.kind in "fiu" and v.size > 1:
                desc += f" min={np.nanmin(v):.4g} max={np.nanmax(v):.4g}"
            elif v.dtype == object:
                desc += f" = {list(v.ravel())[:5]}"
        elif hasattr(v, "_fieldnames"):
            desc = f"struct fields={v._fieldnames}"
        else:
            desc = f"{type(v).__name__} = {v}"
        print(f"  {k}: {desc}")
except NotImplementedError:
    import h5py

    print("  (MATLAB v7.3 / HDF5)")
    with h5py.File(f, "r") as h:
        h.visititems(lambda n, o: print(f"  {n}: {getattr(o, 'shape', '')} {getattr(o, 'dtype', '')}"))
