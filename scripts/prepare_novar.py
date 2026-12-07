"""
v5/code/prepare_novar.py
Strips temporal variance (32 dims) from existing processed data for all 4 atlases.
Input:  data/v4/processed_*/node_features.npy  (190 dims)
Output: data/processed_*_novar/             (158 dims)

Feature layout (190 dims):
  0:128   = mean FC PCA       ← KEEP
  128:160 = variance FC PCA   ← DROP
  160:190 = ComBat tabular    ← KEEP

Output (158 dims):
  0:128   = mean FC PCA
  128:158 = ComBat tabular
"""
import os, numpy as np, shutil
from pathlib import Path

V4   = Path('data/v4')
V5   = (Path(os.environ.get('DUALPOP_DATA', 'data')) / '')

ATLAS_MAP = {
    'processed_cc200':      'processed_cc200_novar',
    'processed_schaefer':   'processed_schaefer_novar',
    'processed_aal':        'processed_aal_novar',
    'processed_dosenbach':  'processed_dosenbach_novar',
}

for src_name, dst_name in ATLAS_MAP.items():
    src = V4 / src_name
    dst = V5 / dst_name
    dst.mkdir(parents=True, exist_ok=True)

    # Check source exists
    if not (src / 'node_features.npy').exists():
        print(f'  SKIP {src_name} — node_features.npy not found')
        continue

    print(f'\n{"="*50}')
    print(f'Processing: {src_name} → {dst_name}')

    # Load and strip variance
    X = np.load(src / 'node_features.npy')  # (N, 190)
    print(f'  Original shape: {X.shape}')

    # Keep mean FC (0:128) + tabular (160:190), drop variance (128:160)
    X_novar = np.concatenate([X[:, :128], X[:, 160:]], axis=1)  # (N, 158)
    print(f'  No-var shape:   {X_novar.shape}')
    assert X_novar.shape[1] == 158, f'Expected 158 dims, got {X_novar.shape[1]}'

    # Save stripped features
    np.save(dst / 'node_features.npy', X_novar)

    # Copy all other files unchanged (labels, site_ids, edge_index, edge_type)
    for fname in ['labels.npy', 'site_ids.npy', 'edge_index.npy', 'edge_type.npy']:
        src_f = src / fname
        if src_f.exists():
            shutil.copy2(src_f, dst / fname)
            print(f'  Copied: {fname}')
        else:
            print(f'  MISSING: {fname}')

    # Verify
    X_check = np.load(dst / 'node_features.npy')
    Y_check = np.load(dst / 'labels.npy')
    print(f'  ✓ Saved: features={X_check.shape}, labels={Y_check.shape}')
    print(f'  ✓ Mean FC dims 0:128 match: {np.allclose(X_check[:, :128], X[:, :128])}')
    print(f'  ✓ Tabular dims 128:158 match: {np.allclose(X_check[:, 128:], X[:, 160:])}')

print('\n✓ All atlases prepared. No-variance data saved to v5/data/')
