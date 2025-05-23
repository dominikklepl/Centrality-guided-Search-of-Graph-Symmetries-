# Centrality-guided Search of Graph Symmetries

Implementation of algorithms for finding graph symmetries using centrality-based optimization approaches.

## Optimisation algorithms implemented
- Simulated Annealing
- Genetic Algorithm
- Gradient-based Approximate Symmetry Search (GRASS)
- Random Search (baseline)
  - run with specified number of iterations
  - run the same time as another method (TODO)

## Quick Start

```bash
# Install dependencies
pip install -r requirements.txt

# Generate training data
python scripts/generate_training_data.py

# Run hyperparameter optimization for the kissing neural algorithm
python scripts/hyperopt_kissing.py

# Run search using genetic algorithms
python run_GA.py
```



## To-do list
[ ] Run random for specified time taken from another algorithm's runtimes
[ ] Script for running annealing on test data
[ ] Script for running GRASS on test data
[ ] How to include QSA

## License

TODO