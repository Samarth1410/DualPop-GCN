# DualPop-GCN

**Edge-Type Aware Heterogeneous Population Graph Learning for ASD Classification from Resting-State fMRI**

Research project · Samarth Agrawal · IIT Delhi

**What if a population graph could learn not only which subjects are connected, but why they are connected?**

DualPop-GCN combines four types of inter-subject relationships with learnable edge-type biases, enabling graph attention to distinguish demographic, neural, acquisition-site and multi-criterion connections.

## Research highlights

| **74.80%** | **77.28%** | **881** | **4** | **39,142** |
| :---: | :---: | :---: | :---: | :---: |
| Accuracy | ROC-AUC | CC200 subjects | Brain atlases | Parameters per model |

*Archived CC200 results: 10-fold CV, 10-seed ensemble; exploratory evaluation with held-out fold tuning, not independent test performance.*

### How does DualPop-GCN compare with prior work?

| Selected ABIDE study | Reported accuracy | DualPop-GCN difference |
|---|---:|---:|
| [Abraham et al. (2017)](https://pubmed.ncbi.nlm.nih.gov/27865923/) | 67.00% | +7.80 pp |
| [Population GCN (2018)](https://doi.org/10.1016/j.media.2018.06.001) | 70.40% | +4.40 pp |
| [ASD-DiagNet (2019)](https://doi.org/10.3389/fninf.2019.00070) | 70.30% | +4.50 pp |
| [Ensemble classifier comparison (2025)](https://pmc.ncbi.nlm.nih.gov/articles/PMC11912182/) | 72.20% | +2.60 pp |
| [CC200 fMRI study (2024)](https://doi.org/10.1145/3704323.3704356) | 75.51% | −0.71 pp |
| **DualPop-GCN (this work)** | **74.80%** | — |

**Why investigate this approach?** Relative to the foundational population GCN, the archived result is numerically 4.40 percentage points higher, while the architecture explicitly models four semantic relationships. Within our own exploratory ablations, the typed graph and learned edge-type bias were associated with higher accuracy than their respective comparison configurations. The combination of competitive reported results, relation-aware message passing and feature analysis motivates further controlled evaluation.

*Cross-study differences are descriptive only: datasets, splits, preprocessing and model selection differ. Our held-out fold tuning makes the reported score optimistic; these numbers do not establish superiority. See the [full literature comparison](#comparison-with-published-literature) and [evaluation audit](docs/evaluation.md).*

### What distinguishes DualPop-GCN?

- **Four-type population graph:** represents demographic, neural connectivity, acquisition-site and multi-criterion relationships explicitly.
- **Edge-Type Aware Graph Attention (ETA-GAT):** combines continuous similarity weights with four learnable relation-type biases in a shared graph-attention network.
- **Dual-stream representation:** integrates 128 functional-connectivity components and 30 harmonised phenotypic features.
- **Contrastive learning and hybrid inference:** learns class-aware embeddings and combines GNN and Ridge predictions across ten seeds.

### What did the experiments reveal?

| Architectural investigation | Archived observation |
|---|---:|
| Removing mean functional connectivity | −6.80 percentage points |
| Replacing typed graph with homogeneous demographic graph | −1.81 pp |
| Removing learned edge-type bias | −1.59 pp |
| Adding temporal variance features | −1.59 pp |

*Changes relative to the separate 74.91% ablation reference. These are exploratory configuration comparisons; see the [evaluation audit](docs/evaluation.md).*

The central research finding is that **feature representation and graph semantics both matter**: the archived experiments suggest that mean functional connectivity and typed interactions are useful components, while adding temporal variance did not improve this configuration.

![End-to-end architecture](assets/architecture.svg)

**Explore:** [Research contributions](#research-motivation-and-contributions) · [Architecture](#architecture) · [Results](#archived-results) · [Literature comparison](#comparison-with-published-literature) · [Reproducibility](#getting-started)

## Research motivation and contributions

Conventional connectivity classifiers process subjects as independent feature vectors. Population GCNs, such as [Parisot et al.](https://doi.org/10.1016/j.media.2018.06.001), instead incorporate relationships between subjects. DualPop-GCN investigates an explicit semantic extension of this paradigm.

| Research contribution | Design choice | Motivation |
|---|---|---|
| Heterogeneous population graph | Four relation types | Distinguish demographic, neural, site and multi-criterion evidence |
| Edge-type aware attention (ETA-GAT) | Learned scalar type bias plus continuous similarity | Allow message passing to respond to both edge strength and relationship category |
| Dual-stream feature representation | Mean FC PCA and harmonised tabular features | Combine neural and phenotypic information |
| Supervised contrastive objective | Classification plus embedding-level loss | Encourage class-aware representations among training nodes |
| Ensemble inference | GNN and Ridge predictions across ten initialisations | Explore robustness to model initialisation |
| Feature and topology analysis | Component ablations and four atlas representations | Investigate the role of temporal variance and graph heterogeneity |

These are the methodological contributions of this implementation, not claims of priority over all prior research.

## Architecture

### 1. Subject-level feature extraction

![Feature extraction pipeline from the project presentation](assets/feature-extraction.jpg)

*Slide 14 of the research presentation: intended CC200 feature extraction pipeline. The illustrated time series and connectivity matrices are schematic; the original raw feature-generation implementation is not included in the repository.*

For CC200, the intended preprocessing uses 200 ROI BOLD time series, overlapping windows of 50 TRs with stride 10, and window-wise Pearson functional-connectivity matrices. The mean matrix is vectorised using its upper triangle (19,900 values), standardised and compressed to 128 PCA components. Thirty harmonised tabular features are concatenated to form one 158-dimensional feature vector per subject.

### 2. Heterogeneous population graph

Each node is a **subject**, not a brain region. The archived CC200 graph contains 881 nodes and 376,986 directed edges.

| Type | Relationship | Intended rule |
|---|---|---|
| 0 | Demographic | Same sex, age difference under five years |
| 1 | Neural similarity | Connectivity similarity above the 80th percentile |
| 2 | Acquisition site | Same imaging site |
| 3 | Multi-criterion | At least two relationship criteria satisfied |

The graph is supplied as precomputed edge indices and relation IDs. This release does not contain the original graph-construction pipeline.

### 3. Edge-type aware graph attention

For an edge from subject i to subject j of type k, the implementation computes a scalar edge attribute:

```text
s_ij = max(cosine(x_i, x_j), 0)
e_ij = c_k * s_ij + b_k

c_0 = 1.0   c_1 = 1.1   c_2 = 1.0   c_3 = 1.2
b_k = trainable scalar embedding of edge type k
```

The edge attribute is passed to PyTorch Geometric's GATConv (edge_dim=1), where it participates in the attention calculation. Unlike a separate relation-specific convolution, this design shares message-passing parameters and uses four learned type embeddings.

```mermaid
flowchart TD
    A["Subject features · N × 158"] --> B["Linear projection · N × 64"]
    B --> C["ETA-GAT layer 1"]
    G["Typed edges + cosine weights + learned biases"] --> C
    C --> D["ETA-GAT layer 2"]
    G --> D
    D --> E["ETA-GAT layer 3"]
    G --> E
    E --> H["Subject embeddings · N × 64"]
    H --> I["MLP classifier · 64 → 32 → 2"]
    H --> J["Ridge classifier"]
    I --> K["10-seed prediction blending"]
    J --> K
```

All three GAT layers use two attention heads, residual connections, layer normalisation and GELU. Training uses dropout 0.5 and DropEdge 0.15.

### 4. Learning objective and prediction

```text
L = L_cross_entropy + 0.15 * L_supervised_contrastive
temperature = 0.5
```

The contrastive term uses training-node labels to encourage same-class embeddings to be close. The MLP classifier predicts two classes, while Ridge provides a complementary prediction stream on the learned embeddings. The historical experiment averages predictions over ten seeds and tunes the blend and classification threshold on held-out folds (see evaluation limitations below).

## Key architectural observations

The archived ablation study explored how input representation and graph configuration influence performance.

| Configuration | Change in accuracy (percentage points) |
|---|---:|
| Without mean FC | −6.80 |
| Homogeneous demographic graph | −1.81 |
| Site-edge variant | −1.70 |
| Without edge-type bias | −1.59 |
| Adding temporal variance | −1.59 |
| ComBat variant | −0.79 |
| Without contrastive loss | −0.34 |
| Multi-type edge variant | −0.23 |

Relative to the separate 74.91% ablation reference. These are exploratory configuration comparisons, not isolated causal estimates. The ComBat variant also changes tabular features, and edge-removal configurations can remap relations. See [evaluation audit](docs/evaluation.md) and [ablation results](results/ablation_metrics.csv).

## Archived results

| Atlas | Subjects | Accuracy (%) | ROC-AUC (%) |
|---|---:|---:|---:|
| CC200 | 881 | 74.80 ± 3.87 | 77.28 |
| AAL-116 | 881 | 73.33 ± 2.62 | 76.10 |
| Schaefer-200 | 881 | 72.99 ± 4.05 | 76.17 |
| Dosenbach-160 | 880 | 72.16 ± 2.50 | 74.80 |

Accuracy is mean ± fold standard deviation. These are historical exploratory results, not independent test estimates: held-out fold labels were used for checkpoint selection, blending and threshold optimisation. The separate ablation reference is 74.91%, not 74.80%. See [evaluation limitations](docs/evaluation.md) and [aggregate results](results/).

## Comparison with published literature

The following selected ABIDE studies provide historical context for population-graph and connectivity-based classifiers. Values are author-reported, not results reproduced using our splits.

| Study | Approach | Reported accuracy | ROC-AUC |
|---|---|---:|---:|
| [Anderson et al. (2013)](https://doi.org/10.3389/fnhum.2013.00599) | Connectivity-based leave-one-out classifier | 60.0% | — |
| [Abraham et al. (2017)](https://pubmed.ncbi.nlm.nih.gov/27865923/) | Multisite connectome classification | 67.0% | — |
| [Parisot et al. (2018)](https://doi.org/10.1016/j.media.2018.06.001) | Population graph convolutional network | 70.4% | — |
| [Eslami et al. (2019), ASD-DiagNet](https://doi.org/10.3389/fninf.2019.00070) | Joint autoencoder and classifier | 70.3% | — |
| [ABIDE classifier comparison (2025)](https://pmc.ncbi.nlm.nih.gov/articles/PMC11912182/) | Ensemble graph classifiers | 72.2% (best ensemble) | 0.77 (GCN) |
| [Diagnosis of ASD Based on fMRI (2024)](https://doi.org/10.1145/3704323.3704356) | fMRI classification, CC200 | 75.51% | — |
| **DualPop-GCN (this work)** | **Typed population graph, attention, contrastive learning and ensemble** | **74.80%** | **0.7728** |

**Interpretation.** The comparison is descriptive, not a controlled benchmark or a claim of superiority. Cohorts, atlases, preprocessing, validation schemes and model-selection procedures differ. Our archived result uses held-out fold labels for checkpoint selection and post-hoc threshold/blend tuning; independently validated performance remains unknown. The direct architectural reference is Parisot et al.; the key research question is whether explicit relation types improve population graphs under identical evaluation conditions.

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
