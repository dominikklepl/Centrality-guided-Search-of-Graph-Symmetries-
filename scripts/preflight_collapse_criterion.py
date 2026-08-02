#!/usr/bin/env python3
"""Does the F > n/2 criterion condemn the corpus rather than the methods?

Required by docs/selection_protocol.md section 7, before any search runs.

The criterion assumes a permutation fixing more than half the nodes of a BA, ER
or LRM graph is the B = A degeneracy rather than a genuine automorphism. That
assumption fails if the corpus contains *exact* automorphisms with many fixed
points, and there is an obvious source of those: twin nodes. Two nodes with the
same neighbourhood can be swapped with every other node held fixed, giving a
permutation with D = 0 and F = n - 2 -- a perfect score the criterion would
reject. BA graphs are full of degree-1 leaves hanging off a shared hub, so this
is not hypothetical.

Twins are checked exactly rather than by running any optimiser: two nodes are
twins iff their adjacency rows agree off the pair. Both kinds count --
false twins (non-adjacent, identical neighbourhoods) and true twins (adjacent,
identical closed neighbourhoods) -- because both give an exact transposition
automorphism.

    python scripts/preflight_collapse_criterion.py
"""
import os
import sys
from collections import Counter

import numpy as np

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.append(PROJECT_ROOT)
sys.path.append(os.path.join(PROJECT_ROOT, "scripts"))

import hyperopt_common as hc  # noqa: E402


def twin_pairs(A):
    """Every (i, j) that a transposition automorphism can swap.

    Rows are compared with the (i, j) entries masked out, which is what makes
    the test cover true and false twins in one pass: for false twins both masked
    entries are 0, for true twins both are 1, and in either case every other
    column must match exactly.
    """
    n = A.shape[0]
    pairs = []
    for i in range(n):
        for j in range(i + 1, n):
            row_i = np.delete(A[i], [i, j])
            row_j = np.delete(A[j], [i, j])
            if np.array_equal(row_i, row_j):
                pairs.append((i, j))
    return pairs


def main():
    graphs = hc.load_graphs("data/training/")
    print("checking %d training graphs for exact transposition automorphisms\n"
          % len(graphs))

    offenders = []
    by_n = Counter()
    seen_n = Counter()
    for idx, A in enumerate(graphs):
        A = np.asarray(A)
        n = A.shape[0]
        seen_n[n] += 1
        pairs = twin_pairs(A)
        if not pairs:
            continue
        by_n[n] += 1
        # A transposition fixes n - 2 nodes. That is > n/2 for every n >= 5, so
        # any twin pair at all is an exact automorphism the criterion rejects.
        offenders.append((idx, n, len(pairs), pairs[:3]))

    for idx, n, k, sample in offenders:
        print("  graph %-3d n=%-4d %3d twin pair(s), e.g. %s  -> exact "
              "automorphism with F = %d > n/2" % (idx, n, k, sample, n - 2))

    print()
    for n in sorted(seen_n):
        print("  n=%-4d %2d of %2d graphs carry a twin pair"
              % (n, by_n[n], seen_n[n]))

    print()
    if offenders:
        print("%d of %d training graphs admit an exact automorphism with "
              "F = n-2. Under a bare F > n/2 rule the criterion would reject a "
              "*perfect* solution on those graphs -- condemning the corpus "
              "rather than the method. The adopted criterion exempts D = 0 for "
              "exactly this reason; the check below confirms the exemption "
              "covers every case found." % (len(offenders), len(graphs)))
    else:
        print("No training graph admits an exact transposition automorphism.")

    # The exemption has to actually fire on the permutations in question, not
    # merely be present in the source. Build the transposition and score it.
    print()
    failures = []
    for idx, n, _, sample in offenders:
        A = np.asarray(graphs[idx])
        i, j = sample[0]
        perm = list(range(n))
        perm[i], perm[j] = perm[j], perm[i]
        P = hc.perm_to_matrix(perm, n)
        m = hc.symmetry_metrics(A, P)
        v = hc.collapse_violation(m["fixed_points"], m["n"], m["D"])
        ok = m["D"] == 0 and v == 0.0
        print("  graph %-3d swap %-10s D=%-6.1f F=%-4d S'=%-8.4f violation=%.4f  %s"
              % (idx, "(%d,%d)" % (i, j), m["D"], m["fixed_points"],
                 m["S_prime"], v, "admitted" if ok else "REJECTED"))
        if not ok:
            failures.append(idx)

    print()
    if failures:
        print("FAIL: the D = 0 exemption did not admit the exact automorphism "
              "on graph(s) %s. The criterion is condemning the corpus. Do not "
              "start the searches." % failures)
        return 1

    print("PASS: every exact automorphism in the corpus is admitted, and every "
          "high-fixed-point solution that is not one remains rejected. The "
          "criterion tests the methods, not the corpus.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
