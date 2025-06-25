#!/bin/bash
# Script to run genetic algorithm on all test files individually
# Organized by graph size, starting with the smallest graphs

cd /home/dominikklepl/Documents/Work/Finding\ Graph\ Symmetries

# nNodes=20 (smallest graphs)
echo "Processing nNodes=20 graphs..."
# python run_genetic.py --file /home/dominikklepl/Documents/Work/Finding\ Graph\ Symmetries/data/test/BA/BA_nNodes20_density15.p --restarts 5 --parallel
# python run_genetic.py --file /home/dominikklepl/Documents/Work/Finding\ Graph\ Symmetries/data/test/BA/BA_nNodes20_density40.p --restarts 5 --parallel
# python run_genetic.py --file /home/dominikklepl/Documents/Work/Finding\ Graph\ Symmetries/data/test/ER/ER_nNodes20_density15.p --restarts 5 --parallel
# python run_genetic.py --file /home/dominikklepl/Documents/Work/Finding\ Graph\ Symmetries/data/test/ER/ER_nNodes20_density40.p --restarts 5 --parallel

# nNodes=50 (medium-sized graphs)
echo "Processing nNodes=50 graphs..."
# python run_genetic.py --file /home/dominikklepl/Documents/Work/Finding\ Graph\ Symmetries/data/test/BA/BA_nNodes50_density15.p --restarts 5 --parallel
# python run_genetic.py --file /home/dominikklepl/Documents/Work/Finding\ Graph\ Symmetries/data/test/BA/BA_nNodes50_density40.p --restarts 5 --parallel
# python run_genetic.py --file /home/dominikklepl/Documents/Work/Finding\ Graph\ Symmetries/data/test/ER/ER_nNodes50_density15.p --restarts 5 --parallel
# python run_genetic.py --file /home/dominikklepl/Documents/Work/Finding\ Graph\ Symmetries/data/test/ER/ER_nNodes50_density40.p --restarts 5 --parallel
# python run_genetic.py --file /home/dominikklepl/Documents/Work/Finding\ Graph\ Symmetries/data/test/LRM_ER_rewired/LRM_ER_nNodes50_density15_rew0.p --restarts 5 --parallel
# python run_genetic.py --file /home/dominikklepl/Documents/Work/Finding\ Graph\ Symmetries/data/test/LRM_ER_rewired/LRM_ER_nNodes50_density40_rew0.p --restarts 5 --parallel
# python run_genetic.py --file /home/dominikklepl/Documents/Work/Finding\ Graph\ Symmetries/data/test/LRM_ER_rewired/LRM_ER_nNodes50_density15_rew1.p --restarts 5 --parallel
# python run_genetic.py --file /home/dominikklepl/Documents/Work/Finding\ Graph\ Symmetries/data/test/LRM_ER_rewired/LRM_ER_nNodes50_density15_rew2.p --restarts 5 --parallel
# python run_genetic.py --file /home/dominikklepl/Documents/Work/Finding\ Graph\ Symmetries/data/test/LRM_ER_rewired/LRM_ER_nNodes50_density15_rew3.p --restarts 5 --parallel
# python run_genetic.py --file /home/dominikklepl/Documents/Work/Finding\ Graph\ Symmetries/data/test/LRM_ER_rewired/LRM_ER_nNodes50_density40_rew1.p --restarts 5 --parallel
# python run_genetic.py --file /home/dominikklepl/Documents/Work/Finding\ Graph\ Symmetries/data/test/LRM_ER_rewired/LRM_ER_nNodes50_density40_rew2.p --restarts 5 --parallel
# python run_genetic.py --file /home/dominikklepl/Documents/Work/Finding\ Graph\ Symmetries/data/test/LRM_ER_rewired/LRM_ER_nNodes50_density40_rew3.p --restarts 5 --parallel

# nNodes=100 (largest graphs)
echo "Processing nNodes=100 graphs..."
# python run_genetic.py --file /home/dominikklepl/Documents/Work/Finding\ Graph\ Symmetries/data/test/BA/BA_nNodes100_density15.p --restarts 5 --parallel
# python run_genetic.py --file /home/dominikklepl/Documents/Work/Finding\ Graph\ Symmetries/data/test/BA/BA_nNodes100_density40.p --restarts 5 --parallel
# python run_genetic.py --file /home/dominikklepl/Documents/Work/Finding\ Graph\ Symmetries/data/test/ER/ER_nNodes100_density15.p --restarts 5 --parallel
# python run_genetic.py --file /home/dominikklepl/Documents/Work/Finding\ Graph\ Symmetries/data/test/ER/ER_nNodes100_density40.p --restarts 5 --parallel
# python run_genetic.py --file /home/dominikklepl/Documents/Work/Finding\ Graph\ Symmetries/data/test/LRM_ER_rewired/LRM_ER_nNodes100_density15_rew0.p --restarts 5 --parallel
# python run_genetic.py --file /home/dominikklepl/Documents/Work/Finding\ Graph\ Symmetries/data/test/LRM_ER_rewired/LRM_ER_nNodes100_density15_rew1.p --restarts 5 --parallel
python run_genetic.py --file /home/dominikklepl/Documents/Work/Finding\ Graph\ Symmetries/data/test/LRM_ER_rewired/LRM_ER_nNodes100_density15_rew2.p --restarts 5 --parallel
python run_genetic.py --file /home/dominikklepl/Documents/Work/Finding\ Graph\ Symmetries/data/test/LRM_ER_rewired/LRM_ER_nNodes100_density15_rew3.p --restarts 5 --parallel
python run_genetic.py --file /home/dominikklepl/Documents/Work/Finding\ Graph\ Symmetries/data/test/LRM_ER_rewired/LRM_ER_nNodes100_density40_rew1.p --restarts 5 --parallel
python run_genetic.py --file /home/dominikklepl/Documents/Work/Finding\ Graph\ Symmetries/data/test/LRM_ER_rewired/LRM_ER_nNodes100_density40_rew2.p --restarts 5 --parallel
python run_genetic.py --file /home/dominikklepl/Documents/Work/Finding\ Graph\ Symmetries/data/test/LRM_ER_rewired/LRM_ER_nNodes100_density40_rew3.p --restarts 5 --parallel
python run_genetic.py --file /home/dominikklepl/Documents/Work/Finding\ Graph\ Symmetries/data/test/LRM_ER_rewired/LRM_ER_nNodes100_density40_rew0.p --restarts 5 --parallel
