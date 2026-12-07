# Input data (not distributed)

The historic study uses ABIDE I preprocessed rs-fMRI. The archive contains derived arrays, but these are intentionally excluded from this release pending data redistribution approval. Place authorised arrays under `data/processed_cc200_novar`, `data/processed_aal_novar`, `data/processed_schaefer_novar`, and `data/processed_dosenbach_novar`.

Each directory requires:
- node_features.npy: float array (N,158), 128 mean FC PCA + 30 tabular
- labels.npy: binary integer vector (N,), ASD=1, control=0
- edge_index.npy: integer array (2,E), zero-based subject row indices
- edge_type.npy: integer vector (E,), relation IDs 0–3
- site_ids.npy: optional for main training, required for site-related investigations

Rows must be consistently ordered across files. Original raw-to-feature and graph-construction code was not supplied. For a private local reproduction with access to the original ZIP, copy each corresponding folder in 06_processed_data to the names above.

Optional auxiliary scripts need additional private inputs: data/v4/processed_cc200/node_features.npy (190 dimensions), data/v3/file_ids.npy, data/v3/parisot_indices.npy, and data/Phenotypic_V1_0b_preprocessed1.csv. These are not supplied. prepare_novar.py expects the four precomputed 190-dimensional directories under data/v4. Do not treat this as raw fMRI preprocessing.
