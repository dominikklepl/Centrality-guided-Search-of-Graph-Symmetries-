"""Delta table for the swap neighbourhood of the symmetry objective.

Robust taboo search scans the whole swap neighbourhood every iteration, so each
of the n(n-1)/2 candidate moves has to cost O(1). That is what this module
maintains: `delta[u, v]` is the exact change in

    D(sigma) = || A - P A P^T ||_F^2 = sum_{i,j} ( A[sigma(i), sigma(j)] - A[i,j] )^2

produced by swapping the images of positions `u` and `v`, for the current
permutation `sigma`. Everything is integer-valued for a 0/1 adjacency matrix and
is computed as such -- no tolerances anywhere.

The formulas are the symmetric, null-diagonal specialisation given by

    G. Paul (2010), "An efficient implementation of the robust tabu search
    heuristic for sparse quadratic assignment problems", European Journal of
    Operational Research 209(3), 215-218 (arXiv:1009.4880), eqs. (3) and (4),

restating Taillard (1991). Our quadratic assignment problem has flow and
distance equal to the same matrix A, which is where the algebra below differs
from the general case: writing Ap[i,j] = A[sigma(i), sigma(j)],

    D = 2||A||_F^2 - 2 sum_{i,j} A[i,j] Ap[i,j]

so only the cross term moves, and for a swap of positions u and v

    delta(u,v) = 4 sum_{k not in {u,v}} ( A[v,k] - A[u,k] ) ( Ap[v,k] - Ap[u,k] ).   (1)

After a swap of (r, s) has been applied, any pair (u, v) disjoint from {r, s}
changes only through its k = r and k = s terms, which gives the O(1) update

    delta'(u,v) = delta(u,v) + 4 ( x[v] - x[u] ) ( y[v] - y[u] ),                     (2)
    x = A[r,:] - A[s,:],   y = Ap[:,s] - Ap[:,r]   (Ap before the swap)

-- one outer product for the whole table. Pairs touching r or s are recomputed
from (1) in O(n) each, so an update costs O(n^2) like the neighbourhood scan.
"""

import numpy as np


def permuted(A, sigma):
    """Ap[i,j] = A[sigma(i), sigma(j)]."""
    sigma = np.asarray(sigma)
    return A[np.ix_(sigma, sigma)]


def cost(A, sigma):
    """D(sigma) = ||A - P A P^T||_F^2, computed from scratch."""
    Ap = permuted(A, sigma)
    d = A - Ap
    return int(np.sum(d * d))


def _delta_rows(delta, A, Ap, rows, diagM=None):
    """Recompute `delta[t, :]` (and its mirror) from eq. (1), for t in `rows`."""
    if diagM is None:
        diagM = np.einsum("ij,ij->i", A, Ap)
    for t in rows:
        m_vt = A @ Ap[t]        # M[v,t] = sum_k A[v,k] Ap[t,k]
        m_tv = Ap @ A[t]        # M[t,v] = sum_k A[t,k] Ap[v,k]
        g = diagM - m_vt - m_tv + diagM[t]
        row = 4 * (g - 2 * A[t] * Ap[t])
        row[t] = 0
        delta[t, :] = row
        delta[:, t] = row
    return delta


def build_delta(A, sigma):
    """The full table of `delta[u, v]` for the permutation `sigma`.

    Symmetric with a zero diagonal (swapping a position with itself is a no-op).
    O(n^3) through one matrix product; called once per restart, not per
    iteration.
    """
    A = np.asarray(A, dtype=np.int64)
    Ap = permuted(A, sigma)
    M = A @ Ap.T                      # M[i,j] = sum_k A[i,k] Ap[j,k]
    d = np.diag(M)
    # G[u,v] = M[v,v] - M[v,u] - M[u,v] + M[u,u], i.e. the sum in (1) taken over
    # every k; the k = u and k = v terms subtracted off amount to 2 A Ap
    # elementwise, because A and Ap both have a null diagonal.
    G = d[None, :] + d[:, None] - M - M.T
    delta = 4 * (G - 2 * A * Ap)
    np.fill_diagonal(delta, 0)
    return delta


def apply_swap(delta, A, Ap, sigma, r, s):
    """Apply the swap of positions `r` and `s`, updating everything in place.

    `delta`, `Ap` and `sigma` must all describe the state *before* the swap; on
    return all three describe the state after it. Returns the applied cost
    change `delta_before[r, s]`, so the caller can keep its running D exact.
    """
    if r == s:
        return 0

    change = int(delta[r, s])

    # (2): the O(1) part, for every pair disjoint from {r, s}.
    # np.subtract.outer(x, x).T[u, v] == x[v] - x[u]
    x = A[r] - A[s]
    y = Ap[:, s] - Ap[:, r]
    delta += 4 * np.subtract.outer(x, x).T * np.subtract.outer(y, y).T

    # Now move to the new permutation: swapping the images of r and s swaps both
    # rows and both columns of Ap.
    sigma[r], sigma[s] = sigma[s], sigma[r]
    Ap[[r, s], :] = Ap[[s, r], :]
    Ap[:, [r, s]] = Ap[:, [s, r]]

    # Pairs touching r or s were not covered by (2); recompute them exactly.
    _delta_rows(delta, A, Ap, (r, s))
    return change
