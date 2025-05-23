from typing import Optional, Tuple

import numpy as np
import torch
from scipy.optimize import linear_sum_assignment


from scipy.sparse.csgraph import laplacian
from scipy.linalg import eigh

def spectral_initialisation(A: np.ndarray, m: int) -> np.ndarray:
    L = laplacian(A, normed=True)
    _, vecs = eigh(L, subset_by_index=[1, m])  # skip the trivial 0 eigenvector
    return vecs.astype(np.float32)


class SymmetryOptSoftmax(torch.nn.Module):
    def __init__(
        self,
        A: np.ndarray,
        m: Optional[int] = None,
        gamma: float = 1.0,
        learning_rate: float = 1e-2,
        fixed_point_penalty_weight: float = 10.0,
        centrality_loss_weight: float = 1.0,
        beta: float = 20.0,
        use_annealing: bool = False,
        use_gumbel: bool = False,
        gumbel_scale: float = 1.0,
        gumbel_anneal: bool = True,
        use_GPU: bool = False,
        max_iter: int = 1000,
        early_stopping_patience: int = 50,
        scheduler_patience: int = 10,
        scheduler_factor: float = 0.5,
        init_method: str = "random",
        verbose: bool = False,
    ):
        super().__init__()
        
        # Store hyperparameters
        self.m_ratio = m
        self.gamma = gamma
        self.learning_rate = learning_rate
        self.fixed_point_penalty_weight = fixed_point_penalty_weight
        self.centrality_loss_weight = centrality_loss_weight
        self.beta = beta
        self.use_annealing = use_annealing
        self.use_gumbel = use_gumbel
        self.gumbel_scale = gumbel_scale
        self.gumbel_anneal = gumbel_anneal
        self.max_iter = max_iter
        self.early_stopping_patience = early_stopping_patience
        self.init_method = init_method
        self.device = torch.device("cuda" if use_GPU else "cpu")
        self.scheduler_patience = scheduler_patience
        self.scheduler_factor = scheduler_factor
        self.verbose = verbose
        
        # Initialize parameters, optimizer, and scheduler
        self.init_with_adjacency(A)
        
    def init_with_adjacency(self, A: np.ndarray) -> None:
        """Initialize parameters and optimizer with the given adjacency matrix."""
        self.A_orig = A.copy()
        self.A = torch.tensor(A, dtype=torch.float32)
        self.n = A.shape[0]
        
        # if m is float, then convert to int as a ratio of n
        if isinstance(self.m_ratio, float):
            self.m = int(self.m_ratio * self.n)
        else:
            self.m = self.m_ratio if self.m_ratio is not None else self.n - 1
        
        # Initialize parameters
        self._init_parameters()
        
        # Initialize optimizer and scheduler
        self._init_optimizer_and_scheduler()
        
    def _init_parameters(self) -> None:
        """Initialize model parameters based on the specified initialization method."""
        if self.init_method == "random":
            self.V = torch.nn.Parameter(torch.rand((self.n, self.m)))
            self.W = torch.nn.Parameter(torch.rand((self.n, self.m)))
        elif self.init_method == "spectral":
            V_init = spectral_initialisation(self.A_orig, self.m)
            self.V = torch.nn.Parameter(torch.tensor(V_init))
            self.W = torch.nn.Parameter(torch.rand((self.n, self.m)))
        elif self.init_method == "glorot":
            V_init = torch.nn.init.kaiming_uniform_(
                torch.empty((self.n, self.m), device=self.device)
            )
            self.V = torch.nn.Parameter(V_init)
            W_init = torch.nn.init.kaiming_uniform_(
                torch.empty((self.n, self.m), device=self.device)
            )
            self.W = torch.nn.Parameter(W_init)
        
        self.to(self.device)
        
    def _init_optimizer_and_scheduler(self) -> None:
        """Initialize optimizer and scheduler."""
        self.optimizer = torch.optim.Adam([self.V, self.W], lr=self.learning_rate)
        
        if self.scheduler_factor is not None:
            self.scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
                self.optimizer,
                mode="min",
                factor=self.scheduler_factor,
                patience=self.scheduler_patience,
            )
        else:
            self.scheduler = None
            
    def reset(self, A: Optional[np.ndarray] = None) -> None:
        """
        Reset the optimizer's state and reinitialize parameters.
        
        Args:
            A: Optional new adjacency matrix. If provided, parameters will be reinitialized
               for this new matrix. If None, use the existing adjacency matrix.
        """
        if A is not None:
            self.init_with_adjacency(A)
        else:
            # Reinitialize parameters
            self._init_parameters()
            # Reinitialize optimizer and scheduler
            self._init_optimizer_and_scheduler()

    def _soft_perm(self, noise_scale: float = 0.0) -> torch.Tensor:
        def norm(x):
            return x / torch.norm(x, dim=1, keepdim=True)

        def ATB(A, B):
            return norm(A) @ norm(B).T

        def sample_gumbel(shape, eps=1e-10):
            U = torch.rand(shape, device=self.device)
            return -torch.log(-torch.log(U + eps) + eps)

        #activation of V and W
        V = self.V
        W = self.W
        
        scores = self.beta * ATB(V, W)
        if noise_scale > 0:
            scores += noise_scale * sample_gumbel(scores.shape)
        return torch.nn.functional.softmax(scores, dim=-1)

    def forward(self, iter_idx: int) -> torch.Tensor:
        if self.use_gumbel:
            scale = (
                self.gumbel_scale * (1 - iter_idx / self.max_iter)
                if self.gumbel_anneal
                else self.gumbel_scale
            )
        else:
            scale = 0.0
        return self._soft_perm(noise_scale=scale)

    def fit(
        self,
        centrality_vector: Optional[torch.Tensor] = None,
    ) -> Tuple[np.ndarray, float]:
        A_orig = self.A_orig
        A = self.A
        if centrality_vector is not None:
            centrality_vector = centrality_vector.to(self.device)

        lam = torch.linalg.matrix_norm(A, ord=2)
        alpha_schedule = (
            torch.linspace(-lam, lam, self.max_iter, device=self.device)
            if self.use_annealing
            else torch.zeros(self.max_iter, device=self.device)
        )

        best_loss = float("inf")
        patience_counter = 0
        P_best = None

        for i in range(self.max_iter):
            alpha = alpha_schedule[i]
            P_soft = self.forward(i)
            PA = P_soft @ A
            PAPt = PA @ P_soft.T
            A_shifted = A - alpha * torch.eye(self.n, device=self.device)
            symmetry_loss = torch.norm(A_shifted - PAPt, p="fro") ** 2 / (
                self.n * (self.n - 1)
            )

            diag = torch.diagonal(P_soft)
            fixed_point_count = torch.sum(diag)
            fixed_point_penalty = torch.sum(diag**2)
            if fixed_point_count > self.n / 2:
                fixed_point_penalty += self.fixed_point_penalty_weight * (
                    fixed_point_count - self.n / 2
                )

            if centrality_vector is not None:
                if centrality_vector.ndim == 1:
                    diff = centrality_vector.unsqueeze(1) - centrality_vector.unsqueeze(
                        0
                    )
                    centrality_loss = torch.sum(P_soft * (diff**2))
                else:
                    C = (centrality_vector - centrality_vector.mean(dim=0)) / (
                        centrality_vector.std(dim=0) + 1e-8
                    )
                    diff = C.unsqueeze(1) - C.unsqueeze(0)
                    centrality_loss = torch.sum(P_soft * torch.sum(diff**2, dim=-1))
            else:
                centrality_loss = 0.0

            row_sum = torch.sum(P_soft, dim=1)
            col_sum = torch.sum(P_soft, dim=0)
            constraint_penalty = torch.sum((row_sum - 1) ** 2) + torch.sum(
                (col_sum - 1) ** 2
            )

            loss = (
                symmetry_loss
                + self.gamma * constraint_penalty
                + self.fixed_point_penalty_weight * fixed_point_penalty
                + self.centrality_loss_weight * centrality_loss
            )

            self.optimizer.zero_grad()
            loss.backward()
            self.optimizer.step()
            
            if self.scheduler is not None:
                self.scheduler.step(loss)

            if loss.item() < best_loss - 1e-6:
                best_loss = loss.item()
                P_best = P_soft.clone().detach()
                patience_counter = 0
            else:
                patience_counter += 1
                if patience_counter >= self.early_stopping_patience:
                    if self.verbose:
                        print(
                            f"Early stopping at iteration {i}"
                        )
                    break

        return self.evaluate(P_best, A_orig)

    def evaluate(
        self, P_soft: torch.Tensor, A_orig: np.ndarray
    ) -> Tuple[np.ndarray, float]:
        P_soft = P_soft.detach().cpu().numpy()
        row_idx, col_idx = linear_sum_assignment(P_soft, maximize=True)
        P_hard = np.zeros_like(P_soft)
        P_hard[row_idx, col_idx] = 1
        A_P = P_hard @ A_orig @ P_hard.T
        loss = np.linalg.norm(A_orig - A_P, ord="fro") ** 2 / (self.n * (self.n - 1))
        return P_hard, P_soft, loss


def multi_restart_symmetry_opt(optimizer=None, num_restarts=5, centrality_vector=None, verbose=False):
    """
    Wrapper with multiple random restarts using SymmetryOptSoftmax class.
    Reuses the same optimizer instance with resets between runs for efficiency.

    Args:
        A: adjacency matrix (torch.Tensor or np.ndarray, shape n x n)
        num_restarts: number of independent initialisations
        centrality_vector: Optional centrality vector for additional constraints
        **kwargs: other arguments passed to SymmetryOptSoftmax constructor

    Returns:
        P_best: hard permutation matrix from best run
        S_best: symmetry value from best run
        all_runs: list of (P, S_value) for each run
    """
    best_final_loss = float("inf")
    best_result = None
    all_runs = []

    for restart in range(num_restarts):
        optimizer.reset()
        
        # Run optimization
        P, _, S_value = optimizer.fit(centrality_vector)
        all_runs.append((P, S_value))

        final_loss = S_value
        if final_loss < best_final_loss:
            best_final_loss = final_loss
            best_result = (P, S_value)

        if verbose:
            print(
                f"Restart {restart + 1}/{num_restarts} finished with final loss {final_loss:.4f}"
            )

    return best_result[0], best_result[1], all_runs
