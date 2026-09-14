"""The selection protocol of docs/selection_protocol.md, asserted.

Every failure mode here was live in the V2 searches on 2026-08-02 and none of
them was visible in any reported score. They are cheap to re-introduce and
expensive to detect, so they are pinned.
"""
import os
import sys

import numpy as np
import pytest

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.append(os.path.join(os.path.dirname(os.path.dirname(
    os.path.abspath(__file__))), "scripts"))

import hyperopt_common as hc  # noqa: E402
from src.utils.objective import multi_restart, restart_key  # noqa: E402


# ---------------------------------------------------------------- inner select

def test_restart_key_prefers_non_degenerate_over_lower_score():
    """The whole point: a degenerate restart scores lower and must still lose."""
    degenerate = restart_key(score=0.02, fixed_points=48, n=50)
    honest = restart_key(score=0.18, fixed_points=3, n=50)
    assert honest < degenerate


def test_restart_key_falls_back_to_score_when_all_degenerate():
    worse = restart_key(score=0.30, fixed_points=40, n=50)
    better = restart_key(score=0.20, fixed_points=45, n=50)
    assert better < worse


def test_exact_automorphism_is_exempt_from_the_fixed_point_test():
    """6 of 60 training graphs have twins; their perfect swap has F = n-2.

    S' = 0 iff D = 0 iff the permutation is an exact automorphism, so a zero
    score must outrank everything regardless of its fixed-point count.
    """
    perfect = restart_key(score=0.0, fixed_points=48, n=50)
    ordinary = restart_key(score=0.15, fixed_points=2, n=50)
    assert perfect < ordinary
    assert perfect[0] == 0


def test_collapse_violation_exempts_only_exact_zero():
    assert hc.collapse_violation(48, 50, D=0.0) == 0.0
    assert hc.collapse_violation(48, 50, D=2.0) == pytest.approx(0.71)
    # The degeneracy that motivated all this: graph 17, F = 48 of 50, D = 8.
    assert hc.collapse_violation(48, 50, D=8.0) > 0.0


def test_twin_transposition_scores_feasible_end_to_end():
    """A path graph's two leaves are false twins; the swap must be admitted."""
    n = 6
    A = np.zeros((n, n))
    # A star: every leaf is a twin of every other, so any leaf swap is exact.
    for leaf in range(1, n):
        A[0, leaf] = A[leaf, 0] = 1
    perm = [0, 2, 1] + list(range(3, n))
    P = hc.perm_to_matrix(perm, n)
    m = hc.symmetry_metrics(A, P)
    assert m["D"] == 0 and m["fixed_points"] == n - 2
    _, violation = hc.score_and_violation(A, P)
    assert violation == 0.0


def test_restart_key_threshold_is_strictly_above_the_collapse_fraction():
    """F = COLLAPSE_FRACTION * n is feasible; the criterion is strictly above it."""
    assert restart_key(0.1, 12, 50)[0] == 0
    assert restart_key(0.1, 13, 50)[0] == 1


class _FakeRun:
    def __init__(self, P, score, fp):
        self._out = (P, score, fp)

    def optimize(self):
        return self._out


def test_multi_restart_rejects_the_collapsed_restart():
    """Best-of-n by score alone returns the collapse; the protocol must not."""
    n = 50
    collapsed = np.eye(n)
    honest = np.roll(np.eye(n), 1, axis=1)
    runs = [
        _FakeRun(collapsed, 0.002, 48),   # spuriously lowest score
        _FakeRun(honest, 0.170, 0),
        _FakeRun(honest, 0.160, 2),
        _FakeRun(honest, 0.190, 1),
    ]
    it = iter(runs)
    P, score, fp = multi_restart(lambda seed, i: next(it), n_runs=4, seed=None)
    assert fp == 2 and score == pytest.approx(0.160)


# --------------------------------------------------------------- trial folding

def _graphs(sizes):
    return [np.zeros((n, n)) for n in sizes]


def test_max_catches_the_single_graph_collapse_the_mean_misses():
    """The exact blind spot that let a collapsing configuration be adopted.

    One graph of sixty at F = 48 of 50 contributes 0.71/60 = 0.0118 to the mean,
    under the 0.02 tolerance then in force. The max sees it.
    """
    n_graphs = 60
    violations = [0.0] * (n_graphs - 1) + [hc.collapse_violation(48, 50)]
    results = [(0.1, v) for v in violations]
    _, (max_v, mean_v), stats = hc.fold_results(results, _graphs([50] * n_graphs))
    assert mean_v < 0.02          # invisible to the old statistic
    assert max_v == pytest.approx(0.71)
    assert stats["n_collapsed"] == 1


def test_constraint_is_zero_exactly_when_nothing_collapsed():
    results = [(0.1, 0.0)] * 10
    _, (max_v, mean_v), stats = hc.fold_results(results, _graphs([20] * 10))
    assert max_v == 0.0 and mean_v == 0.0 and stats["n_collapsed"] == 0


def test_mean_orders_infeasible_trials_that_the_max_ties():
    """The reason the constraint is a pair and not just the maximum."""
    one = [(0.1, 0.0)] * 59 + [(0.1, 0.4)]
    many = [(0.1, 0.4)] * 30 + [(0.1, 0.0)] * 30
    _, (max_a, mean_a), _ = hc.fold_results(one, _graphs([50] * 60))
    _, (max_b, mean_b), _ = hc.fold_results(many, _graphs([50] * 60))
    assert max_a == max_b          # the max cannot tell them apart
    assert mean_a < mean_b         # the mean can


def test_value_is_the_honest_metric_even_when_collapsed():
    """Under the constraint treatment the score is never suppressed."""
    results = [(0.02, 0.46)]
    value, _, _ = hc.fold_results(results, _graphs([50]))
    assert value == pytest.approx(0.02)


# ------------------------------------------------------------------- selection

class _FakeTrial:
    def __init__(self, number, value, max_v, mean_v, n_collapsed):
        self.number = number
        self.value = value
        self.state = type("S", (), {"name": "COMPLETE"})()
        self.user_attrs = {hc.CONSTRAINT_ATTR: [max_v, mean_v],
                           "n_collapsed": n_collapsed}


class _FakeStudy:
    def __init__(self, trials):
        self.trials = trials


def test_no_tolerance_a_single_collapsed_graph_is_infeasible():
    assert hc.is_feasible(_FakeTrial(0, 0.1, 0.0, 0.0, 0))
    assert not hc.is_feasible(_FakeTrial(1, 0.1, 0.001, 0.0001, 1))


def test_adoption_takes_the_best_feasible_not_the_best_overall():
    study = _FakeStudy([
        _FakeTrial(0, 0.02, 0.46, 0.008, 1),   # lowest value, collapsed
        _FakeTrial(1, 0.11, 0.0, 0.0, 0),
        _FakeTrial(2, 0.09, 0.0, 0.0, 0),      # the answer
    ])
    best, feasible = hc.best_feasible_trial(study)
    assert feasible and best.number == 2


def test_salvage_counts_graphs_before_severity_and_score():
    study = _FakeStudy([
        _FakeTrial(0, 0.05, 0.10, 0.05, 30),   # mildest max, but collapses 30
        _FakeTrial(1, 0.12, 0.46, 0.008, 1),   # the answer: one graph only
        _FakeTrial(2, 0.03, 0.46, 0.020, 3),
    ])
    best, feasible = hc.best_feasible_trial(study)
    assert not feasible and best.number == 1


def test_salvage_breaks_ties_on_trial_number():
    study = _FakeStudy([
        _FakeTrial(7, 0.1, 0.2, 0.01, 2),
        _FakeTrial(3, 0.1, 0.2, 0.01, 2),
    ])
    best, _ = hc.best_feasible_trial(study)
    assert best.number == 3


def test_qsa_violation_predicate_matches_restart_key():
    """QSA selects on `violation > 0`; it must mean what restart_key means.

    QSA cannot call restart_key -- it holds a violation, not a fixed-point count
    -- so the equivalence is asserted rather than assumed. It covers the D = 0
    exemption too: an exact automorphism has violation 0 and must rank as
    non-degenerate under both.
    """
    cases = [(0.18, 3, 50, 1.0), (0.02, 48, 50, 8.0), (0.0, 48, 50, 0.0),
             (0.1, 25, 50, 1.0), (0.1, 26, 50, 1.0), (0.15, 18, 20, 2.0)]
    for score, fp, n, D in cases:
        violation = hc.collapse_violation(fp, n, D)
        assert (violation > 0.0) == bool(restart_key(score, fp, n)[0]), (
            f"disagreement at score={score} F={fp} n={n} D={D}")


def test_qsa_restart_loop_rejects_the_collapsed_run():
    """The selection QSA actually performs, on the tuple it actually holds."""
    runs = [(0.002, 0.46), (0.170, 0.0), (0.160, 0.0), (0.190, 0.0)]
    best, best_key = (float("inf"), 0.0), None
    for candidate in runs:
        key = (1 if candidate[1] > 0.0 else 0, candidate[0])
        if best_key is None or key < best_key:
            best, best_key = candidate, key
    assert best == (0.160, 0.0)


# ----------------------------------------------------------------- continuation

class _S:
    def __init__(self, name):
        self.state = type("S", (), {"name": name})()


class _Cfg:
    def __init__(self, trials):
        self.trials = trials


def test_remaining_trials_treats_the_budget_as_a_total():
    """A resubmitted search must finish the budget, not run a second one."""
    study = _FakeStudy([_S("COMPLETE")] * 120 + [_S("PRUNED")] * 80)
    assert hc.remaining_trials(_Cfg(500), study) == 300


def test_remaining_trials_ignores_trials_a_kill_left_running():
    """Counting them would silently shrink the budget by the killed workers."""
    study = _FakeStudy([_S("COMPLETE")] * 10 + [_S("RUNNING")] * 3)
    assert hc.remaining_trials(_Cfg(500), study) == 490


def test_remaining_trials_is_zero_once_the_target_is_met():
    study = _FakeStudy([_S("COMPLETE")] * 500 + [_S("FAIL")] * 4)
    assert hc.remaining_trials(_Cfg(500), study) == 0


def test_remaining_trials_matches_optuna_on_a_fresh_study():
    assert hc.remaining_trials(_Cfg(500), _FakeStudy([])) == 500


def test_collapse_fraction_agrees_between_search_and_optimisers():
    """A method must never return a solution its own search calls infeasible."""
    from src.utils import objective as obj
    assert obj.COLLAPSE_FRACTION == hc.COLLAPSE_FRACTION
