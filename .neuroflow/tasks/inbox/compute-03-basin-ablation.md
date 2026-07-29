---
id: compute-03
title: Component ablation for BASIN
reviewers: [R3, R4.3]
type: experiment
effort: medium
---

R4.3 lists the components to ablate; all are already exposed as constructor arguments in
`src/basin/opt.py` and present in `hyperparameters/basin_hyperopt/best_params.pkl`:

| Component | Argument / param |
|---|---|
| fixed-point regularisation | `fixed_point_penalty_weight` |
| double-stochasticity regularisation | `constrain_dstoch`, `gamma` |
| embedding regularisation | `constrain_l2`, `lambda_l2` |
| orthogonality regularisation | `constrain_ortho`, `lambda_ortho` |
| embedding dimension | `m` (`m_int`, `m_is_ratio`) |
| projection strategy | `eval_mode` (currently `hungarian`) |

R3 puts it as: unclear whether learned embeddings, the regularisation terms, or the
discretisation drive the gains over QSA. A leave-one-out sweep answers both.

Note `lambda_ortho` is absent from the tuned best_params while `constrain_ortho` is
present — check whether orthogonality regularisation was actually active in V1.
