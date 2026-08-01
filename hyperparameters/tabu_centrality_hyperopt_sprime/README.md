# tabu_centrality hyperparameter search

- Tuning objective: **sprime**
- Best value: 200.069985019803
- Trials: 3
- Training data: `data/training/`

## Best parameters

- tenure_lo_ratio: 1.1496870933552545
- tenure_span: 0.012350696577481468
- beta: 0.8123245085588685
- candidate_fraction: 0.8408205087604007
- bias_strength: 0.03357296705351793
- w_eigenvector: 0.18182496720710062
- w_betweenness: 0.18340450985343382
- w_degree: 0.3042422429595377
- w_clustering: 0.5247564316322378

Tabu search, variant sgts_mix. Run with `--metric sprime` to tune against the fixed-point-normalised score.
