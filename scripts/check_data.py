"""Check shape, alignment and numeric validity of locally authorised input arrays."""
from pathlib import Path
import os
import numpy as np

for atlas in ("cc200", "aal", "schaefer", "dosenbach"):
    p = Path(os.environ.get("DUALPOP_DATA", "data")) / f"processed_{atlas}_novar"
    x, y, ei, et = (np.load(p / f"{name}.npy", allow_pickle=False)
                     for name in ("node_features", "labels", "edge_index", "edge_type"))
    assert x.shape == (len(y), 158) and y.ndim == 1
    assert np.isfinite(x).all() and set(np.unique(y)) == {0, 1}
    assert ei.ndim == 2 and ei.shape[0] == 2 and ei.shape[1] == len(et)
    assert np.issubdtype(ei.dtype, np.integer) and ei.min() >= 0 and ei.max() < len(y)
    assert set(np.unique(et)) == {0, 1, 2, 3}
    print(f"{atlas}: {len(y)} nodes; {len(et)} edges; OK")
