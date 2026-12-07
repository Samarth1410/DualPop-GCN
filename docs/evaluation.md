# Evaluation audit

The supplied experiment logs corroborate the reported multi-atlas numbers. They do not establish unbiased generalisation.

- StratifiedKFold uses diagnosis labels only, not joint site/diagnosis stratification as the manuscript claims.
- The same held-out fold is used to choose checkpoints by AUC, tune the GNN/Ridge blend and choose decision thresholds; reported performance is therefore optimistic.
- Full graph transduction uses unlabeled held-out node features. Cross-entropy and contrastive loss use training nodes only. Precomputed PCA, harmonisation and graph-construction provenance is incomplete, so leakage-free preprocessing cannot be established. Verify whether diagnosis entered ComBat covariates.
- GATConv receives an edge attribute, not a directly implemented multiplicative normalisation. A negative embedding bias alone does not prove scanner invariance.
- The ComBat ablation substitutes nine raw tabular variables plus zero-padding for thirty harmonised features; it does not isolate harmonisation. Multi-type removal remaps those edges; site removal also remaps multi-type edges. Interpret as configuration comparisons.
- The manuscript ADNI tables are blank. No ADNI validation claim is supported.
- Figure generator simulates training curves and can substitute synthetic embeddings. Those figures and unverifiable plots are excluded.
- Proposed next evaluation: nested train/validation/test splits, training-only preprocessing fits with documented transductive access, fixed outer-test predictions, and independent-site/ABIDE II validation. Report uncertainty, calibration and subgroup performance.
