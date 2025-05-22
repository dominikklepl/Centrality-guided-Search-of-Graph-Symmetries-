# Centrality-guided Search of Graph Symmetries

This project implements and evaluates various methods for finding graph symmetries using optimization approaches.

## Project Structure

```
.
├── data/                    # Training and test data
│   ├── training/           # Training datasets
│   └── test/               # Test datasets
├── scripts/                # Utility scripts
│   ├── generate_training_data.py
│   └── hyperopt_kissing.py
├── src/                    # Source code
│   ├── data/              # Data handling and graph sampling
│   ├── kissing/           # Kissing number optimization
│   ├── genetic_algorithm/ # GA implementation
│   └── neural/            # Neural network models
├── solutions/             # Computed solutions
└── mlruns/               # MLflow experiment tracking
```

## Setup

1. Clone the repository:
```bash
git clone https://github.com/dominikklepl/Centrality-guided-Search-of-Graph-Symmetries-.git
```

2. Install the requirements:
```bash
pip install -r requirements.txt
```

## Usage

### Generating Training Data
```bash
python scripts/generate_training_data.py
```

### Running Hyperparameter Optimization
```bash
python scripts/hyperopt_kissing.py
```

## Features

- Graph symmetry detection using various algorithms
- Efficient optimization techniques
- Support for different graph types (BA, ER, LRM)
- Visualization tools for analysis

## Experiment Tracking

Experiments are tracked using MLflow, with metrics including:
- Mean symmetry value
- Optimization parameters
- Model performance metrics

## License

MIT License

Copyright (c) 2025 Dominik Klepl