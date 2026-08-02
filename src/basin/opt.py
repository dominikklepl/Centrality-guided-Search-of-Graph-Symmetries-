from typing import Optional, Tuple

import numpy as np
import torch
from scipy.optimize import linear_sum_assignment


from scipy.sparse.csgraph import laplacian
from scipy.linalg import eigh

from ..utils.objective import restart_key


#: Sharpening exponents used by the "wide" rounding pool. The soft matrix is
#: raised elementwise to each of these and re-normalised towards double
#: stochasticity before assignment, so a single descent produces several
#: distinct hard permutations to choose between. Values straddle 1: <1 flattens
#: the row distributions and lets Hungarian weigh the runners-up, >1 sharpens
#: towards the argmax.
ROUNDING_TAUS = (0.5, 2.0, 4.0)

#: Sinkhorn sweeps applied after sharpening. Convergence is not needed -- the
#: result is only an input to Hungarian assignment, which is invariant to
#: further row/column scaling once the relative order stabilises.
SINKHORN_ITERS = 20


def _sinkhorn(M: np.ndarray, iters: int = SINKHORN_ITERS) -> np.ndarray:
    """Alternately normalise rows and columns of a non-negative matrix."""
    Q = np.asarray(M, dtype=np.float64).copy()
    Q[Q < 0] = 0.0
    Q += 1e-12
    for _ in range(iters):
        Q /= Q.sum(axis=1, keepdims=True)
        Q /= Q.sum(axis=0, keepdims=True)
    return Q


def _greedy_argmax(scores: np.ndarray) -> np.ndarray:
    """Repeatedly take the largest remaining entry, striking out its row/column."""
    P = np.zeros_like(scores)
    work = scores.copy()
    lowest = work.min() - 1.0
    for _ in range(scores.shape[0]):
        i, j = np.unravel_index(np.argmax(work), work.shape)
        P[i, j] = 1
        work[i, :] = lowest
        work[:, j] = lowest
    return P


def _hungarian(scores: np.ndarray) -> np.ndarray:
    P = np.zeros_like(scores)
    row_idx, col_idx = linear_sum_assignment(scores, maximize=True)
    P[row_idx, col_idx] = 1
    return P


def _forbid_diagonal(scores: np.ndarray) -> np.ndarray:
    """A copy of `scores` with i -> i made the least attractive assignment."""
    out = scores.copy()
    np.fill_diagonal(out, scores.min() - 1.0)
    return out


def spectral_initialisation(A: np.ndarray, m: int) -> np.ndarray:
    L = laplacian(A, normed=True)
    _, vecs = eigh(L, subset_by_index=[1, m])  # skip the trivial 0 eigenvector
    return vecs.astype(np.float32)


class BASIN(torch.nn.Module):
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
        lambda_l2: float = 0.0,
        lambda_ortho: float = 0.0,
        ortho_form: str = "column",
        rounding: str = "standard",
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
        self.device = torch.device("cuda" if use_GPU else "cpu")
        self.scheduler_patience = scheduler_patience
        self.scheduler_factor = scheduler_factor
        self.lambda_l2 = lambda_l2
        self.lambda_ortho = lambda_ortho
        # "column": ||S^T S - I_m||, the submitted form. "auto": penalise the Gram
        # of whichever side is smaller, i.e. ||S S^T - I_n|| when m > n. See
        # _compute_loss for why the two differ.
        if ortho_form not in ("column", "auto"):
            raise ValueError(f"ortho_form must be 'column' or 'auto', got {ortho_form!r}")
        self.ortho_form = ortho_form
        # "standard": the three roundings the submitted results used. "wide":
        # those plus the sharpened variants, see evaluate(). Default keeps every
        # existing configuration byte-identical.
        if rounding not in ("standard", "wide"):
            raise ValueError(f"rounding must be 'standard' or 'wide', got {rounding!r}")
        self.rounding = rounding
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

        # Identity for the orthogonality penalty, allocated once per graph rather
        # than twice per iteration. At m = 4910 that allocation is 96 MB of eye
        # per call and dominated the descent loop.
        if self.lambda_ortho > 0:
            self._ortho_rows = self.ortho_form == "auto" and self.m > self.n
            k = self.n if self._ortho_rows else self.m
            self._ortho_eye = torch.eye(k, device=self.device)
        else:
            self._ortho_rows = False
            self._ortho_eye = None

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
            self.T = torch.nn.Parameter(T / torch.norm(T, dim=1, keepdim=True))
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
        centrality_matrix: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """Compute the total loss for the BASIN optimization."""
        PA = P_soft @ A
        PAPt = PA @ P_soft.T

        diag = torch.diagonal(P_soft)
        FP = torch.sum(diag**2)
        # S' denominator, n(n-1) - F(F-1). Two corrections over the submitted
        # version, which computed `n(n-1) - 2*FP*(FP-1)` with no lower bound:
        #
        #  * the factor 2 has no counterpart in Eq. (eq:s_fp_value) and halves the
        #    number of fixed points the denominator can absorb;
        #  * with no floor the denominator turns negative once FP grows (past
        #    ~0.71n at n=100 with the factor 2), which flips the sign of
        #    symmetry_loss and leaves it unbounded below. Descent is then
        #    *rewarded* for creating fixed points, and no finite
        #    fixed_point_penalty_weight can oppose it, because that penalty grows
        #    only linearly in FP while -||.||^2/denominator diverges. Measured on
        #    the S'-tuned configuration: 4.9% of restarts at n=100 returned the
        #    identity permutation and 7.6% exceeded n/2 fixed points, against
        #    0% at n=50, where the flip point is out of reach.
        #
        # No permutation has exactly n-1 fixed points, so barring the identity
        # gives F <= n-2 and hence n(n-1) - F(F-1) >= 4n-6 > 0. Clamping there is
        # the same bound src/annealing/sprime.py relies on, and it is inactive for
        # every permutation the algorithm is allowed to return.
        denominator = torch.clamp(
            self.n * (self.n - 1) - FP * (FP - 1), min=float(4 * self.n - 6)
        )
        symmetry_loss = torch.norm(A - PAPt, p="fro") ** 2 / denominator

        # Barrier, not a linear penalty. The submitted form was
        #
        #     fpw * sum(diag^2) / n
        #
        # which is bounded above by `fpw`, since sum(diag^2) <= n. The identity has
        # symmetry_loss 0, so its total loss is just `fpw`, while a non-degenerate
        # solution pays symmetry_loss ~ 0.3. Any fpw below that makes the identity
        # the global minimiser of the loss -- and the search range starts at 0.01.
        # Measured with the S'-tuned fpw = 0.2205: 5/5 restarts converged to the
        # identity on BA n=100 d40.
        #
        # f / (1 - f) with f = sum(diag^2)/n diverges as the soft permutation
        # approaches the identity, so no finite fpw admits it. This is the
        # continuous counterpart of the hard `mfp = n-2` cap in
        # src/annealing/sprime.py and of the `F > n/2` rejection in the GA family:
        # the identity leaves the feasible set instead of being priced. Below
        # f ~ 0.5 the barrier stays within a factor of two of the old linear
        # penalty, so tuned weights keep their previous meaning in the regime the
        # algorithm actually operates in. The clamp caps it at fpw * (n-1), which
        # keeps the loss finite for autograd.
        fp_fraction = torch.sum(diag**2) / self.n
        fixed_point_penalty = self.fixed_point_penalty_weight * (
            fp_fraction / torch.clamp(1.0 - fp_fraction, min=1.0 / self.n)
        )

        # Centrality guidance: a reward on soft assignments between nodes of
        # similar centrality, using the same similarity matrix
        # M[i, j] = 1 / (division_constant + |c_i - c_j|) that SGSA, SGGA, SGPSO
        # and SGQSA use. `centrality_matrix` is expected mean-normalised
        # (M / mean(M)), which the callers do.
        #
        # The rewrite matters. The submitted form was an *unnormalised* sum,
        # sum(P_soft * diff^2), added to a symmetry_loss that is normalised (it is
        # soft S', so ~0.1-0.3). Summing over a doubly stochastic matrix is O(n),
        # reaching ~100 at n = 100: guidance up to a thousand times the objective
        # it was added to, and n-dependent, so no single weight could mean the
        # same thing at two graph sizes. The 1-D branch also never applied
        # centrality_loss_weight, so on a single centrality vector the weight was
        # inert and the guidance could not be turned down at all. Both branches
        # are gone rather than patched -- an earlier negative result for guided
        # BASIN is uninterpretable under either.
        #
        # Dividing by n makes this a per-row mean, i.e. O(w) and bounded, on the
        # same scale as symmetry_loss at every n. The flat limit (M -> ones, the
        # top of the division_constant range) contributes exactly -w regardless of
        # P_soft, because softmax rows sum to one, so it is inert as a gradient --
        # the same "off corner" scripts/guidance_status.py reads.
        if centrality_matrix is not None and self.centrality_loss_weight > 0:
            centrality_loss = -self.centrality_loss_weight * (
                torch.sum(P_soft * centrality_matrix) / self.n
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

        # Orthogonality penalty. S and T are n x m, so ||S^T S - I_m|| asks the m
        # columns to be orthonormal, which needs m <= n: the Gram of an n x m
        # matrix has rank at most n, so for m > n the target is unreachable and the
        # term has an irreducible floor of ~sqrt(m - n). It then acts as shrinkage
        # rather than as orthogonality, and it costs O(n m^2) per iteration -- 60x
        # the rest of the step at m = 4910, n = 100.
        #
        # ortho_form="auto" penalises the Gram of the smaller side instead, so for
        # m > n the constraint becomes row orthonormality, ||S S^T - I_n||, which is
        # attainable whenever m >= n and costs O(n^2 m). The submitted
        # configuration had constrain_ortho=False, so the published results never
        # evaluated either branch.
        if self.lambda_ortho > 0:
            if self._ortho_rows:
                gram_S = self.S @ self.S.T
                gram_T = self.T @ self.T.T
            else:
                gram_S = self.S.T @ self.S
                gram_T = self.T.T @ self.T
            ortho_S = torch.norm(gram_S - self._ortho_eye)
            ortho_T = torch.norm(gram_T - self._ortho_eye)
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
        centrality_matrix: Optional[torch.Tensor] = None,
    ) -> Tuple[np.ndarray, float]:
        """Optimise, optionally under centrality guidance (SGBASIN).

        ``centrality_matrix`` is the mean-normalised similarity matrix
        ``centrality_similarity(A, ...) / mean(...)``; ``None`` leaves the plain
        arm byte-identical. See ``_compute_loss`` for the scaling.
        """
        A_orig = self.A_orig
        A = self.A
        if centrality_matrix is not None:
            centrality_matrix = centrality_matrix.to(self.device)

        best_loss = float("inf")
        patience_counter = 0
        P_best = None

        for i in range(self.max_iter):
            P_soft = self.forward(i)
            loss = self._compute_loss(P_soft, A, centrality_matrix)

            self.optimizer.zero_grad()
            loss.backward()
            self.optimizer.step()

            if self.scheduler is not None:
                self.scheduler.step(loss.detach())

            if loss.detach().item() < best_loss:
                best_loss = loss.detach().item()
                P_best = P_soft.clone().detach()
                patience_counter = 0
            else:
                patience_counter += 1
                if patience_counter >= self.early_stopping_patience:
                    if self.verbose:
                        print(f"Early stopping at iteration {i}")
                    break

        return self.evaluate(P_best, A_orig)

    def score(self, P_hard: np.ndarray, A_orig: np.ndarray) -> Tuple[float, float]:
        """Score a hard permutation as (S, S').

        S' is returned as ``inf`` outside the feasible set ``F <= n-2``, which is
        what stops any selection step from returning the identity, whose S is
        zero by construction and therefore globally minimal.

        The bound is ``n-2`` rather than the ``n/2`` this used to apply: n-2 is
        the bound the annealing and tabu families enforce, and the decision of
        2026-08-01 makes it the one feasible set every reported method searches.
        n/2 survives in ``hyperopt_common.objective_score``, where it is a
        tuning device rather than a constraint on the answer. Since the rounding
        pool below always contains a diagonal-forbidden candidate, whose F is 0,
        the feasible set here is never empty.
        """
        A_P = P_hard @ A_orig @ P_hard.T
        D = float(np.linalg.norm(A_orig - A_P, ord="fro") ** 2)
        s = D / (self.n * (self.n - 1))

        fixed_points = int(round(float(np.trace(P_hard))))
        denominator = self.n * (self.n - 1) - fixed_points * (fixed_points - 1)
        if fixed_points > self.n - 2 or denominator <= 0:
            return s, float("inf")
        return s, D / denominator

    def evaluate(
        self, P_soft: torch.Tensor, A_orig: np.ndarray
    ) -> Tuple[np.ndarray, np.ndarray, float]:
        """
        Convert soft permutation matrix to hard permutation and evaluate symmetry loss.

        Three roundings are computed and the best kept -- the ``eval_mode``
        argument this class used to take was never read here, so it described a
        choice the code did not make.

        The comparison is made on S', not S: S is minimised by the identity, so
        ranking candidates by S made the rounding step prefer a degenerate
        permutation whenever one was available.

        The third rounding is Hungarian assignment with the diagonal forbidden. It
        exists because the fixed-point penalty in ``_compute_loss`` sees the *soft*
        diagonal, which at the tuned ``beta`` is near-uniform and so near-zero,
        while the rounded permutation can still have many fixed points: measured on
        BA n=100 d40, F ~ 70 with a soft penalty of effectively nothing. Fixed
        points are therefore produced by the rounding, not by the descent, and no
        weight on a soft penalty can prevent them. Forbidding the diagonal
        guarantees an F = 0 candidate always exists, so the S' comparison always
        has a non-degenerate option to choose. It is a candidate rather than a
        constraint, so genuine fixed points are still available when they score
        better under S'.

        Ties (all candidates rejected for lying outside ``F <= n-2``) fall back
        to whichever has fewest fixed points.

        ``rounding="wide"`` keeps those three candidates and adds seven more:
        greedy argmax with the diagonal forbidden, and both Hungarian variants
        applied to the soft matrix sharpened by each exponent in
        ``ROUNDING_TAUS`` and re-normalised towards double stochasticity. All
        ten are still ranked by S', and the original three remain in the pool,
        so for a given ``P_soft`` the wide pool can never score worse than the
        standard one -- it is a strictly larger set under the same criterion.
        The cost is a handful of O(n^3) assignments against 2000 Adam steps.

        The motivation is that the descent and the rounding are only loosely
        coupled: the soft matrix at the tuned ``beta`` is far from a permutation,
        so which permutation it is closest to depends on how "closest" is
        measured. Sampling several measures costs almost nothing and removes an
        arbitrary choice.

        Args:
            P_soft: Soft permutation matrix
            A_orig: Original adjacency matrix

        Returns:
            P_hard: Hard permutation matrix
            P_soft_np: Soft permutation matrix as numpy array
            loss: Symmetry score S of the returned permutation
        """
        P_soft_np = P_soft.detach().cpu().numpy()

        pool = [
            _hungarian(P_soft_np),
            _greedy_argmax(P_soft_np),
            _hungarian(_forbid_diagonal(P_soft_np)),
        ]

        if self.rounding == "wide":
            pool.append(_greedy_argmax(_forbid_diagonal(P_soft_np)))
            for tau in ROUNDING_TAUS:
                sharpened = _sinkhorn(P_soft_np ** tau).astype(P_soft_np.dtype)
                pool.append(_hungarian(sharpened))
                pool.append(_hungarian(_forbid_diagonal(sharpened)))

        candidates = []
        for P_hard in pool:
            s, s_prime = self.score(P_hard, A_orig)
            candidates.append((s_prime, int(round(float(np.trace(P_hard)))), s, P_hard))

        s_prime, _, loss, P_hard = min(candidates, key=lambda c: (c[0], c[1]))

        return P_hard, P_soft_np, loss


def multi_restart(
    optimizer=None, num_restarts=5, centrality_matrix=None, verbose=False, seed=None
):
    """
    Wrapper with multiple random restarts of BASIN.
    Reuses the same optimizer instance with resets between runs for efficiency.

    Args:
        optimizer: BASIN instance
        num_restarts: number of independent initialisations
        centrality_matrix: Optional mean-normalised centrality similarity matrix
            (the guided arm, SGBASIN); None runs the plain arm. A sequence of
            matrices, one per restart, is the blend schedule every other guided
            arm follows (``src/utils/objective.py:guidance_matrices``): under
            "all" the four measures are cycled across the restarts, under
            "mixture" the same blend is repeated. Either way BASIN spends
            exactly ``num_restarts`` descents, so no blend mode buys compute.
        verbose: print progress
        seed: Optional seed for reproducibility

    Returns:
        P_best: hard permutation matrix from best run
        S_best: symmetry value S of the best run
        all_runs: list of (P, S_value) for each run

    The best run is chosen by S', not by the returned S: restarts differ in their
    number of fixed points, and S ranks a degenerate restart above a good one.
    ``S_best`` is still reported as S so the stored per-restart values keep the
    meaning ``scripts/collect_results.py`` expects.
    """
    best_final_loss = float("inf")
    best_result = None
    best_key = None
    all_runs = []

    # A bare matrix (or None) is one guidance for every restart; a sequence is
    # the per-restart schedule. Tested by identity rather than by length so a
    # single-restart schedule is still read as a schedule.
    if centrality_matrix is None or isinstance(centrality_matrix, torch.Tensor):
        schedule = [centrality_matrix] * num_restarts
    else:
        schedule = list(centrality_matrix)
        if len(schedule) != num_restarts:
            raise ValueError(
                f"guidance schedule has {len(schedule)} entries for "
                f"{num_restarts} restarts"
            )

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
        P, _, S_value = optimizer.fit(schedule[restart_idx])
        all_runs.append((P, S_value))

        _, final_loss = optimizer.score(P, optimizer.A_orig)
        # Non-degenerate restarts first, then S'; see
        # src/utils/objective.py:restart_key and docs/selection_protocol.md.
        # The key also covers the case where every restart is rejected for
        # leaving the feasible set (F > n-2) and every S' is inf: the ordering
        # is total, so `best_result` is never left as None.
        fixed_points = int(round(float(np.trace(P))))
        key = restart_key(final_loss, fixed_points, P.shape[0])
        if best_key is None or key < best_key:
            best_final_loss = final_loss
            best_key = key
            best_result = (P, S_value)

        if verbose:
            print(
                f"Restart {restart_idx + 1}/{num_restarts} finished with final loss {final_loss:.4f}"
            )

    return best_result[0], best_result[1], all_runs
