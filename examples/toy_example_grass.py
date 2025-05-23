import os
import sys
import time
import numpy as np
import networkx as nx
# import pickle

# Add project root to path for importing from src
PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.append(PROJECT_ROOT)


from src.data.graph_sampling import sample_erdos_renyi, sample_lateral_random_model  # noqa: E402
from src.grass.opt import GRASS, multi_restart  # noqa: E402

# %%
graph = sample_erdos_renyi(
    num_nodes=100,
    edge_density=0.5,
    seed=4)
graph = sample_lateral_random_model(
    num_nodes=100,
    base_density=0.15,
    symmetry_density=0.15
)

# fname = os.path.join(PROJECT_ROOT, "data", "test", "LRM_ER_rewired", "LRM_ER_nNodes50_density15_rew0.p")
# # load pickle file
# with open(fname, "rb") as f:
#     graphs = pickle.load(f)
# A = graphs[0]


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
opt = GRASS(
    A=np.zeros((10, 10)), 
    m = 300,
    gamma=0.016555750113019723,
    learning_rate=0.006674477415214183,
    fixed_point_penalty_weight=605.0606109479212,
    beta=30.397414884417987,
    max_iter=20000,
    early_stopping_patience=100,
    eval_mode="argmax",
    lambda_l2=1e-2,
    lambda_ortho=1e-2,
    verbose=True,
)
opt.reset(A)

P, S_value, all_runs = multi_restart(
    optimizer=opt,
    num_restarts=3,
    verbose=True,
    )
end = time.time()

print(f"Symmetry of the graph: {S_value:.4f}")
print(f"Fixed points: {np.sum(np.diag(P))}")
print(f"Time taken: {end - start:.4f} seconds")
# %%