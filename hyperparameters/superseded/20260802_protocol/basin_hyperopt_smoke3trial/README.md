# basin hyperparameter search

- Tuning objective: **sprime**
- Best value: 0.11804638339475432
- Trials: 3
- Training data: `data/training/`

## Best parameters

- learning_rate: 0.0011290133559092666
- init_method: random
- fixed_point_penalty_weight: 4.956817332011589
- beta: 7.843315701928461
- m_is_ratio: True
- m_float: 5.482721643422796
- constrain_dstoch: False
- constrain_l2: True
- lambda_l2: 0.6569128640939177
- constrain_ortho: False
- use_scheduler: True
- scheduler_factor: 0.9600152432765353
- scheduler_patience: 2

umbriel has no GPU nodes, so use_GPU is taken from the BASIN_USE_GPU environment variable (default off).
