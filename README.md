# Centrality-guided Search of Graph Symmetries

Implementation of algorithms for finding graph symmetries using centrality-based optimization approaches.

## Optimisation algorithms implemented
- Simulated Annealing (SA) - with and without centrality help
- Genetic Algorithm
- Gradient-based Approximate Symmetry Search (GRASS)
- Quadratic Approximate Symmmetry (QSA)
- Particle Swarm Optimisation 
- Random Search (baseline)

## Quick Start

```bash
# Install dependencies
pip install -r requirements.txt

# Generate training data
python scripts/generate_training_data.py

# Run search using different optimisers
python run_ga.py
python run_qsa.py
python run_grass.py
python run_random.py
# etc
```

## Evaluation
For fair comparison of S values but accounting for fixed points we design a normalised score:

Normalised Score = 1 - ((1 - S / S_max) * (1 - FixedPoints / n))

S_max is determined for each individual graph. This should typically be the random search result, so the score is normalised to the relative improvement over baseline value.

## License

TODO