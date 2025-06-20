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


class GRASS(torch.nn.Module):
    def __init__(
        self,
        A: np.ndarray,
        m: Optional[int] = None,
        gamma: float = 1.0,
        learning_rate: float = 1e-2,
        fixed_point_penalty_weight: float = 10.0,
        centrality_loss_weight: float = 1.0,
        beta: float = 20.0,
        use_GPU: bool = False,
        max_iter: int = 1000,
        early_stopping_patience: int = 50,
        scheduler_patience: int = 10,
        scheduler_factor: float = 0.5,
        init_method: str = "random",
        eval_mode: str = "hungarian",
        lambda_l2: float = 0.0,
        lambda_ortho: float = 0.0,
        verbose: bool = False,
        seed: Optional[int] = None,
    ):
        super().__init__()

        # Store hyperparameters
        self.m_ratio = m
        self.gamma = gamma
        self.learning_rate = learning_rate
        self.fixed_point_penalty_weight = fixed_point_penalty_weight
        self.centrality_loss_weight = centrality_loss_weight
        self.beta = beta
        self.max_iter = max_iter
        self.early_stopping_patience = early_stopping_patience
        self.init_method = init_method
        self.eval_mode = eval_mode
        self.device = torch.device("cuda" if use_GPU else "cpu")
        self.scheduler_patience = scheduler_patience
        self.scheduler_factor = scheduler_factor
        self.lambda_l2 = lambda_l2
        self.lambda_ortho = lambda_ortho
        self.verbose = verbose
        self.seed = seed

        # Set random seed if provided
        if self.seed is not None:
            torch.manual_seed(self.seed)
            np.random.seed(self.seed)

        # Initialize parameters, optimizer, and scheduler
        self.init_with_adjacency(A)

    def init_with_adjacency(self, A: np.ndarray) -> None:
        """Initialize parameters and optimizer with the given adjacency matrix."""
        self.A_orig = A.copy()
        self.A = torch.tensor(A, dtype=torch.float32, device=self.device)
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
        # Set random seed again to ensure consistent initialization
        if self.seed is not None:
            torch.manual_seed(self.seed)
            np.random.seed(self.seed)
            
        if self.init_method == "random":
            S = torch.rand((self.n, self.m), device=self.device)
            T = torch.rand((self.n, self.m), device=self.device)
            self.S = torch.nn.Parameter(S / torch.norm(S, dim=1, keepdim=True))
            self.T = torch.nn.Parameter(T/ torch.norm(T, dim=1, keepdim=True))
        elif self.init_method == "barycenter":
            self.S = torch.nn.Parameter(
                torch.ones((self.n, self.m), device=self.device) / self.n
            )
            self.T = torch.nn.Parameter(
                torch.ones((self.n, self.m), device=self.device) / self.n
            )
        elif self.init_method == "spectral":
            S_init = spectral_initialisation(self.A_orig, self.m)
            self.S = torch.nn.Parameter(torch.tensor(S_init))
            self.T = torch.nn.Parameter(torch.rand((self.n, self.m)))
        elif self.init_method == "kaiming":
            S_init = torch.nn.init.kaiming_uniform_(
                torch.empty((self.n, self.m), device=self.device)
            )
            self.S = torch.nn.Parameter(S_init)
            T_init = torch.nn.init.kaiming_uniform_(
                torch.empty((self.n, self.m), device=self.device)
            )
            self.T = torch.nn.Parameter(T_init)

        self.to(self.device)

    def _init_optimizer_and_scheduler(self) -> None:
        """Initialize optimizer and scheduler."""
        self.optimizer = torch.optim.Adam([self.S, self.T], lr=self.learning_rate)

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
        # Reset random seed if specified
        if self.seed is not None:
            torch.manual_seed(self.seed)
            np.random.seed(self.seed)
            
        if A is not None:
            self.init_with_adjacency(A)
        else:
            # Reinitialize parameters
            self._init_parameters()
            # Reinitialize optimizer and scheduler
            self._init_optimizer_and_scheduler()

    def forward(self, iter_idx: int) -> torch.Tensor:
        S_norm = self.S / torch.norm(self.S, dim=1, keepdim=True)
        T_norm = self.T / torch.norm(self.T, dim=1, keepdim=True)

        scores = self.beta * (S_norm @ T_norm.T)
        scores = torch.nn.functional.softmax(scores, dim=-1)

        return scores

    def _compute_loss(
        self,
        P_soft: torch.Tensor,
        A: torch.Tensor,
        centrality_vector: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """Compute the total loss for the GRASS optimization."""
        PA = P_soft @ A
        PAPt = PA @ P_soft.T
        
        diag = torch.diagonal(P_soft)
        FP = torch.sum(diag**2)
        denominator = (self.n * (self.n - 1)) - (2*FP*(FP-1))
        symmetry_loss = torch.norm(A - PAPt, p="fro") ** 2 / denominator
        
        fixed_point_penalty = torch.sum(diag**2) / self.n
        fixed_point_penalty = self.fixed_point_penalty_weight * fixed_point_penalty

        if centrality_vector is not None:
            if centrality_vector.ndim == 1:
                diff = centrality_vector.unsqueeze(1) - centrality_vector.unsqueeze(0)
                centrality_loss = torch.sum(P_soft * (diff**2))
            else:
                C = (centrality_vector - centrality_vector.mean(dim=0)) / (
                    centrality_vector.std(dim=0) + 1e-8
                )
                diff = C.unsqueeze(1) - C.unsqueeze(0)
                centrality_loss = self.centrality_loss_weight * torch.sum(
                    P_soft * torch.sum(diff**2, dim=-1)
                )
        else:
            centrality_loss = 0.0


        if self.gamma > 0:
            row_sum = torch.sum(P_soft, dim=1)
            col_sum = torch.sum(P_soft, dim=0)
            constraint_penalty = torch.sum((row_sum - 1) ** 2) + torch.sum(
                (col_sum - 1) ** 2
            )
            constraint_penalty = self.gamma * constraint_penalty
        else:
            constraint_penalty = 0.0

        # L2 regularisation
        if self.lambda_l2 > 0:
            l2_reg = self.lambda_l2 * (
                torch.norm(self.S) ** 2 + torch.norm(self.T) ** 2
            )
        else:
            l2_reg = 0.0

        # Orthogonality penalty
        if self.lambda_ortho > 0:
            ortho_S = torch.norm(
                self.S.T @ self.S - torch.eye(self.m, device=self.device)
            )
            ortho_T = torch.norm(
                self.T.T @ self.T - torch.eye(self.m, device=self.device)
            )
            ortho_penalty = self.lambda_ortho * (ortho_S + ortho_T)
        else:
            ortho_penalty = 0.0

        return (
            symmetry_loss
            + constraint_penalty
            + fixed_point_penalty
            + centrality_loss
            + l2_reg
            + ortho_penalty
        )

    def fit(
        self,
        centrality_vector: Optional[torch.Tensor] = None,
    ) -> Tuple[np.ndarray, float]:
        A_orig = self.A_orig
        A = self.A
        if centrality_vector is not None:
            centrality_vector = centrality_vector.to(self.device)

        best_loss = float("inf")
        patience_counter = 0
        P_best = None

        for i in range(self.max_iter):
            P_soft = self.forward(i)
            loss = self._compute_loss(P_soft, A, centrality_vector)

            self.optimizer.zero_grad()
            loss.backward()
            self.optimizer.step()

            if self.scheduler is not None:
                self.scheduler.step(loss)

            if loss.item() < best_loss:
                best_loss = loss.item()
                P_best = P_soft.clone().detach()
                patience_counter = 0
            else:
                patience_counter += 1
                if patience_counter >= self.early_stopping_patience:
                    if self.verbose:
                        print(f"Early stopping at iteration {i}")
                    break

        return self.evaluate(P_best, A_orig)

    def evaluate(
        self, P_soft: torch.Tensor, A_orig: np.ndarray
    ) -> Tuple[np.ndarray, float]:
        """
        Convert soft permutation matrix to hard permutation and evaluate symmetry loss.

        Args:
            P_soft: Soft permutation matrix
            A_orig: Original adjacency matrix

        Returns:
            P_hard: Hard permutation matrix
            P_soft_np: Soft permutation matrix as numpy array
            loss: Symmetry loss
        """
        P_soft_np = P_soft.detach().cpu().numpy()

        # Hungarina method
        row_idx, col_idx = linear_sum_assignment(P_soft_np, maximize=True)
        P_hard_hungarian = np.zeros_like(P_soft_np)
        P_hard_hungarian[row_idx, col_idx] = 1
        
        A_P = P_hard_hungarian @ A_orig @ P_hard_hungarian.T
        loss_hungarian = np.linalg.norm(A_orig - A_P, ord="fro") ** 2 / (self.n * (self.n - 1))
            
        # Greddy argmax method
        P_hard_argmax = np.zeros_like(P_soft_np)
        # Make a copy to modify values as we assign
        scores = P_soft_np.copy()
        for _ in range(P_soft_np.shape[0]):
            # Find max value in the entire matrix
            i, j = np.unravel_index(np.argmax(scores), scores.shape)
            P_hard_argmax[i, j] = 1
            scores[i, :] = -1
            scores[:, j] = -1

        A_P = P_hard_argmax @ A_orig @ P_hard_argmax.T
        loss_argmax = np.linalg.norm(A_orig - A_P, ord="fro") ** 2 / (self.n * (self.n - 1))


        # Choose the best method based on the loss
        if loss_hungarian < loss_argmax:
            P_hard = P_hard_hungarian
            loss = loss_hungarian
        else:
            P_hard = P_hard_argmax
            loss = loss_argmax
        
        return P_hard, P_soft_np, loss


def multi_restart(
    optimizer=None, num_restarts=5, centrality_vector=None, verbose=False, seed=None
):
    """
    Wrapper with multiple random restarts of GRASS.
    Reuses the same optimizer instance with resets between runs for efficiency.

    Args:
        optimizer: GRASS instance
        num_restarts: number of independent initialisations
        centrality_vector: Optional centrality vector for additional constraints
        verbose: print progress
        seed: Optional seed for reproducibility

    Returns:
        P_best: hard permutation matrix from best run
        S_best: symmetry value from best run
        all_runs: list of (P, S_value) for each run
    """
    best_final_loss = float("inf")
    best_result = None
    all_runs = []
    
    # Set seed if provided for reproducible restarts
    if seed is not None:
        np.random.seed(seed)
        restart_seeds = np.random.randint(0, 2**32, size=num_restarts)
    else:
        restart_seeds = [None] * num_restarts

    for restart_idx, restart_seed in enumerate(restart_seeds):
        # If seed was provided, use a different derived seed for each restart
        if restart_seed is not None:
            optimizer.seed = restart_seed
            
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
                f"Restart {restart_idx + 1}/{num_restarts} finished with final loss {final_loss:.4f}"
            )

    return best_result[0], best_result[1], all_runs
