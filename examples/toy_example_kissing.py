import os
import sys
import time
import numpy as np
import torch
import networkx as nx

# Add project root to path for importing from src
PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.append(PROJECT_ROOT)


from src.data.graph_sampling import sample_erdos_renyi  # noqa: E402
from src.kissing.opt import SymmetryOptSoftmax, multi_restart_symmetry_opt  # noqa: E402

graph = sample_erdos_renyi(
    num_nodes=20,
    edge_density=0.1,
    seed=42)

# %%
# Compute centrality measures
# betweenness = nx.betweenness_centrality(graph)
# degree = nx.degree_centrality(graph)
# clustering = nx.clustering(graph)

# # Create a tensor with shape [N, 3] where each row contains the three centrality measures for a node
# N = graph.number_of_nodes()
# C = torch.zeros((N, 2), dtype=torch.float32)

# for i in range(N):
#     # C[i, 0] = betweenness[i]
#     C[i, 0] = degree[i]
#     # C[i, 2] = clustering[i]

A = nx.to_numpy_array(graph)

# %%
start = time.time()
opt = SymmetryOptSoftmax(
    A=np.zeros((10, 10)), 
    m = 50,
    gamma=0.016555750113019723,
    learning_rate=0.006674477415214183,
    fixed_point_penalty_weight=605.0606109479212,
    centrality_loss_weight=0.001,
    beta=30.397414884417987,
    use_annealing=False,
    use_gumbel=False,
    use_GPU=False,
    max_iter=20000,
    early_stopping_patience=100,
    scheduler_factor=None,
    init_method="random",
)
opt.reset(A)
print(opt.m)

# %%
P, S_value, all_runs = multi_restart_symmetry_opt(
    optimizer=opt,
    num_restarts=3
    )
end = time.time()

print(f"Symmetry of the graph: {S_value:.4f}")
print(f"Fixed points: {np.sum(np.diag(P))}")
print(f"Time taken: {end - start:.4f} seconds")
# %%
