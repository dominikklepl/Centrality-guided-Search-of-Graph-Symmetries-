# Centrality-guided Search of Graph Symmetries

Implementation of algorithms for finding graph symmetries using centrality-based optimization approaches.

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

## Features

- Symmetry detection using centrality-guided optimization
- Support for multiple graph types:
  - Barabási-Albert (BA)
  - Erdős-Rényi (ER)
  - Lateral Random Model (LRM)
- MLflow integration for experiment tracking
- Visualization tools

## License

TODO