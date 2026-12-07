# DualPop-GCN

**Heterogeneous population graph learning with edge-type aware attention for ASD classification from resting-state fMRI**

Research prototype | Samarth Agrawal | IIT Delhi

DualPop-GCN investigates how different inter-subject relationships and functional connectivity features affect graph-based classification on the ABIDE I cohort. It combines a typed population graph, edge-conditioned graph attention, supervised contrastive learning, and multi-seed prediction ensembling.

![Architecture overview](assets/architecture.svg)

## Research questions

- Can typed relationships improve over a demographic-only population graph?
- How does temporal connectivity variance interact with graph message passing?
- How sensitive are results to the brain parcellation?

## Architecture

Each subject is represented by 128 mean functional-connectivity PCA features and 30 tabular features. Four edge categories represent demographic, neural similarity, acquisition-site and multi-criterion relationships. The implementation projects 158 inputs to 64 hidden dimensions, uses three residual PyG GATConv layers with scalar edge attributes, and trains with cross-entropy plus supervised contrastive loss on training nodes. A Ridge classifier on learned embeddings provides an additional prediction stream.

## Archived results

| Atlas | Subjects | Accuracy (%) | ROC-AUC (%) |
|---|---:|---:|---:|
| CC200 | 881 | 74.80 ± 3.87 | 77.28 |
| AAL-116 | 881 | 73.33 ± 2.62 | 76.10 |
| Schaefer-200 | 881 | 72.99 ± 4.05 | 76.17 |
| Dosenbach-160 | 880 | 72.16 ± 2.50 | 74.80 |

Accuracy is mean ± fold standard deviation. These are historical exploratory results, not independent test estimates: held-out fold labels were used for checkpoint selection, blending and threshold optimisation. The separate ablation reference is 74.91%, not 74.80%. See [evaluation limitations](docs/evaluation.md) and [aggregate results](results/).

## Repository structure

- `scripts/`: archived experiment implementations, with portable paths
- `data/`: input specification; subject-level arrays are not distributed
- `results/`: aggregate CSVs and historical logs
- `assets/`: architecture diagram
- `docs/`: methodology and evaluation audit

## Getting started

Python 3.10 or 3.11 is recommended. Install a PyTorch build compatible with your hardware, then:

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
python scripts/check_data.py
python scripts/train_all_atlases.py
```

Run commands from the repository root. Select a GPU externally with CUDA_VISIBLE_DEVICES if necessary. The training script uses CUDA when available and otherwise CPU. The archived protocol is computationally intensive; no full retraining has been performed as part of packaging.

The required precomputed arrays must be obtained or reconstructed separately; see [data specification](data/README.md). The v5 archive does not contain the original raw fMRI-to-feature/graph pipeline, nor all inputs required by the auxiliary ablations. Consequently this is a partial reproduction package, not a raw-data end-to-end pipeline.

## Research status

Work in progress. External-cohort validation has not been established. Not a clinical diagnostic tool. No state-of-the-art or priority claim is made without independently verified literature and matched evaluation.

## Citation and access

If you use this research, please acknowledge DualPop-GCN and contact the project author for the appropriate citation. Publication details and licensing are pending confirmation.
