#!/bin/bash
# Launch script for Hyperparameter Optimization

# Get the directory where this script is located
SCRIPT_DIR="$( cd "$( dirname "${BASH_SOURCE[0]}" )" &> /dev/null && pwd )"

# Change to project directory
cd "$SCRIPT_DIR"

# Activate virtual environment
source venv/bin/activate

# Run the hyperparameter optimization script
python scripts/hyperopt_sa_centrality.py
python scripts/hyperopt_sa.py
python scripts/hyperopt_qsa.py
python scripts/hyperopt_basin.py
