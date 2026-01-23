# QSA Hyperparameter Optimization Results

Best trial value: 0.11409947668594285

## Best Parameters:

- c: 1.0757145009191693
- init_method: barycenter


Use these parameters in the `QSA` class in `src/qsa/opt.py`:
- `c`: The fixed point penalty parameter
- `init_method`: The initialization method for the doubly stochastic matrix
- `max_iter`: Maximum number of Frank-Wolfe iterations
