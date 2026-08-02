"""Contract tests for the tabu-search arms (TS and SGTS)."""

import glob
import sys
import os

import networkx as nx
import numpy as np
import pytest

from src.tabu.delta import cost
from src.tabu.tabu import robust_tabu, sprime
from src.tabu.tabu_centrality import (CENTRALITIES, guided_tabu, make_guidance,
                                      mixture_similarity, similarity_matrix)


def graph(n, p, seed=3):
    return nx.to_numpy_array(nx.gnp_random_graph(n, p, seed=seed), dtype=int)


def score_from_scratch(A, state):
    n = len(state)
    f = sum(1 for i, v in enumerate(state) if i == v)
    return sprime(cost(A, state), n, f)


@pytest.mark.parametrize("n,p", [(20, 0.15), (30, 0.4), (50, 0.15)])
def test_returned_score_matches_recomputation(n, p):
    A = graph(n, p)
    state, value = robust_tabu(A, iterations=300, runs=2, seed=1)
    assert value == pytest.approx(score_from_scratch(A, state), rel=0, abs=1e-12)


@pytest.mark.parametrize("n,p", [(20, 0.15), (30, 0.4)])
def test_identity_is_never_returned(n, p):
    A = graph(n, p)
    state, value = robust_tabu(A, iterations=500, runs=2, seed=2)
    assert list(state) != list(range(n))
    fixed = sum(1 for i, v in enumerate(state) if i == v)
    assert fixed <= n - 2
    assert value > 0.0


def test_fixed_point_cap_is_respected_at_every_step():
    """With mfp = 0 no accepted state may have a fixed point."""
    A = graph(30, 0.15)
    state, _ = robust_tabu(A, iterations=400, runs=1, seed=4, fp=0)
    assert all(i != v for i, v in enumerate(state))


@pytest.mark.parametrize("frac", [1.0, 0.5])
def test_constant_centrality_reduces_to_plain_tabu(frac):
    """Guidance that cannot discriminate must not change the search."""
    A = graph(30, 0.15)
    n = A.shape[0]
    M = np.ones((n, n))  # constant centrality -> every swap scores identically
    plain = robust_tabu(A, iterations=200, runs=2, seed=11)
    guided = robust_tabu(A, iterations=200, runs=2, seed=11,
                         guidance=make_guidance(M, frac))
    assert plain[0] == guided[0]
    assert plain[1] == guided[1]


def test_full_candidate_fraction_reduces_to_plain_tabu():
    A = graph(30, 0.15)
    plain = robust_tabu(A, iterations=200, runs=2, seed=12)
    guided = guided_tabu(A, iterations=200, runs=2, seed=12,
                         candidate_fraction=1.0)
    assert plain[0] == guided[0]
    assert plain[1] == guided[1]


def test_guidance_mask_is_symmetric_and_non_empty():
    A = graph(40, 0.15)
    M = similarity_matrix(A, "eigenvector", 0.1)
    guidance = make_guidance(M, 0.1)
    rng = np.random.default_rng(0)
    for _ in range(5):
        mask = guidance(rng.permutation(40))
        assert np.array_equal(mask, mask.T)
        assert mask[np.triu_indices(40, k=1)].any()


@pytest.mark.parametrize("kind", CENTRALITIES)
def test_every_centrality_runs(kind):
    A = graph(25, 0.2)
    state, value = guided_tabu(A, iterations=150, runs=1, seed=5,
                               centrality_type=kind, candidate_fraction=0.3)
    assert value == pytest.approx(score_from_scratch(A, state), rel=0, abs=1e-12)


def test_more_iterations_do_not_hurt():
    """The incumbent best is monotone in the budget for a fixed seed."""
    A = graph(40, 0.15)
    short = robust_tabu(A, iterations=100, runs=1, seed=9)[1]
    long = robust_tabu(A, iterations=1000, runs=1, seed=9)[1]
    assert long <= short


def test_mixture_reduces_to_single_centrality():
    """A simplex vertex reproduces that centrality's guidance exactly.

    This is what makes the mixture space a strict superset of the
    single-centrality space rather than a competitor to it, so the tuner can
    never do worse than `sgts` given enough trials.
    """
    A = graph(30, 0.3, 3)
    for c in CENTRALITIES:
        w = {k: (1.0 if k == c else 0.0) for k in CENTRALITIES}
        M_mix = mixture_similarity(A, w, beta=0.1)
        M_one = similarity_matrix(A, c, beta=0.1)
        # Equal up to the unit-mean rescaling, which is a positive scalar and so
        # leaves the candidate ranking -- the only thing M is used for -- intact.
        assert np.allclose(M_mix, M_one / M_one.mean())


def test_mixture_weights_are_normalised_and_robust():
    A = graph(20, 0.3, 4)
    flat = mixture_similarity(A, {c: 1.0 for c in CENTRALITIES})
    scaled = mixture_similarity(A, {c: 7.0 for c in CENTRALITIES})
    assert np.allclose(flat, scaled)
    # All-zero weights must not divide by zero; fall back to the flat mixture.
    assert np.allclose(mixture_similarity(A, {c: 0.0 for c in CENTRALITIES}), flat)


def test_all_centralities_never_worse_than_its_arms():
    """`centrality_type="all"` returns the best of the four, so it dominates."""
    A = graph(30, 0.3, 5)
    kw = dict(iterations=300, tenure_lo=0.5, tenure_hi=0.6, fp=0,
              candidate_fraction=0.3, beta=0.1)
    _, best_all = guided_tabu(A, centrality_type="all", runs=4, seed=11, **kw)
    singles = [guided_tabu(A, centrality_type=c, runs=1, seed=11 + i, **kw)[1]
               for i, c in enumerate(CENTRALITIES)]
    assert best_all <= min(singles) + 1e-12


@pytest.mark.parametrize("n,p,fp", [(20, 0.15, None), (25, 0.4, 0), (30, 0.15, 0)])
def test_incremental_state_never_drifts(n, p, fp):
    """Audit D, delta, F, fix and P against a from-scratch recompute every step.

    `test_returned_score_matches_recomputation` only pins the *returned* score,
    which `robust_tabu` recomputes anyway; a drift in the maintained state would
    slip past it while silently corrupting which move the scan picks.
    """
    A = graph(n, p, seed=7)
    robust_tabu(A, iterations=200, runs=1, seed=3, fp=fp, audit=True)


def test_guided_arms_get_the_same_number_of_runs_as_the_plain_arm(monkeypatch):
    """Budget parity across the ablation: `"all"` must not buy extra restarts.

    `"all"` fans the runs out over the four centralities. If the split rounded up
    -- or if `per_run` were read as runs-per-centrality -- the guided arm would
    quietly get 4x the restarts of the plain arm and the ablation would measure
    budget, not guidance.
    """
    from src.tabu import tabu_centrality as tc

    seen = []
    real = tc.robust_tabu

    def counting(A, **kw):
        seen.append(kw.get("runs", 1))
        return real(A, **kw)

    monkeypatch.setattr(tc, "robust_tabu", counting)
    A = graph(20, 0.3, 8)
    kw = dict(iterations=50, fp=0, candidate_fraction=0.3, seed=1)
    for ct in ("all", "mixture", "degree"):
        seen.clear()
        tc.guided_tabu(A, centrality_type=ct, runs=4,
                       weights={c: 1.0 for c in CENTRALITIES}, **kw)
        assert sum(seen) == 4, f"{ct} used {sum(seen)} runs, expected 4"


def test_raw_score_agrees_with_the_search_objective():
    """`run_tabu.raw_score` and `delta.cost` must be the same S up to n(n-1).

    The CSVs store `raw_score`; `collect_results.py` rebuilds S' from it. If that
    disagreed with what the search optimised, every reported tabu number would be
    a different quantity from the one the tuner selected on.
    """
    import run_tabu

    A = graph(30, 0.3, 9)
    n = A.shape[0]
    rng = np.random.default_rng(0)
    for _ in range(20):
        perm = rng.permutation(n)
        assert run_tabu.raw_score(A, perm) == pytest.approx(
            cost(A, list(perm)) / (n * (n - 1)), rel=1e-12)


def test_stored_value_and_fixed_points_reconstruct_the_reported_sprime():
    """End-to-end: what `process_graph` writes must rebuild the search's S'.

    Runs the real entry point on a one-graph pickle and checks the CSV the way
    `scripts/collect_results.py` reads it -- Value and Fixed_Points -> S' -- against
    a direct recomputation from the stored permutation.
    """
    import pickle
    import tempfile

    import pandas as pd

    import run_tabu

    A = graph(20, 0.3, 10)
    n = A.shape[0]
    with tempfile.TemporaryDirectory() as tmp:
        gdir = os.path.join(tmp, "solutions", "ER")
        os.makedirs(gdir)
        gfile = os.path.join(gdir, "ER_nNodes20_density30.p")
        with open(gfile, "wb") as fh:
            pickle.dump({0: A}, fh)

        cwd = os.getcwd()
        os.chdir(tmp)
        try:
            res = run_tabu.process_graph(
                gfile, 0, num_restarts=2, seed=1,
                params={"iterations": 100, "tenure_lo_ratio": 0.5,
                        "tenure_span": 0.1, "max_fixed_points": 0})
            csv = glob.glob(os.path.join(tmp, "**", "*_sim0.csv"), recursive=True)
            assert res is not None and len(csv) == 1
            runs = pd.read_csv(csv[0])
        finally:
            os.chdir(cwd)

    assert len(runs) == 2
    for row in runs.itertuples():
        perm = [getattr(row, f"Node_{i}") for i in range(n)]
        assert sorted(perm) == list(range(n))
        F = sum(i == v for i, v in enumerate(perm))
        assert F == row.Fixed_Points
        assert F == 0, "the search was run with max_fixed_points=0"
        assert row.Value == pytest.approx(cost(A, perm) / (n * (n - 1)), rel=1e-12)
        # The S' collect_results.py reconstructs from the two stored columns.
        rebuilt = row.Value * n * (n - 1) / (n * (n - 1) - F * (F - 1))
        assert rebuilt == pytest.approx(score_from_scratch(A, perm), rel=1e-12)


def test_mixture_weights_survive_the_round_trip_to_the_runner():
    """The runner must reconstruct the tuner's weights, or refuse to run.

    `weights` is assembled from four separate suggestions, so it never reaches
    `study.best_params`. A pickle missing it would make `guided_tabu` fall back
    to a uniform mixture -- a configuration the search never selected -- without
    any error.

    `mixture_weights` is the shared reader every guided runner uses, so this
    refusal is not one runner's private diligence.
    """
    from src.utils.objective import mixture_weights

    w = {c: 0.25 + 0.1 * i for i, c in enumerate(CENTRALITIES)}
    assert mixture_weights({"guidance_blend": "mixture", "weights": w}) == w
    flat = {f"w_{c}": v for c, v in w.items()}
    assert mixture_weights(dict(flat, guidance_blend="mixture")) == w
    assert mixture_weights({"guidance_blend": "all"}) is None
    with pytest.raises(SystemExit):
        mixture_weights({"guidance_blend": "mixture"})


def test_iteration_budget_is_fixed_and_not_searched(monkeypatch):
    """`iterations` is a constant, absent from the space, above the onset.

    Tuning it does not tune a hyperparameter, it hands the tuner control of how
    much compute the method gets: the first V2 searches picked 4112 for TS
    against 6915 for SGTS, and that difference alone accounts for about half the
    arms' S' gap. Both arms must therefore be given the same fixed budget.

    It must nonetheless sit *above* the collapse onset (~7758 iterations per run
    at n=100). A budget small enough to make the near-identity unreachable would
    make TS the one method whose feasible set is enforced by its stopping rule
    rather than by the constraint every other method faces.

    The dimension must be absent from the space, not present with collapsed
    bounds, so TPE is never asked to model a constant.
    """
    sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "scripts"))
    import hyperopt_tabu as ht

    class Trial:
        def __init__(self):
            self.asked = []

        def suggest_float(self, name, lo, hi, log=False):
            self.asked.append(name)
            return lo

        def suggest_int(self, name, lo, hi, log=False):
            self.asked.append((name, lo, hi, log))
            return lo

    t = Trial()
    params = ht.suggest(t)
    assert not any(a == "iterations" or (isinstance(a, tuple) and a[0] == "iterations")
                   for a in t.asked), "iterations must not be a suggestion"
    assert params["iterations"] == ht.ITERATIONS
    assert ht.ITERATIONS > 7758, "budget must not hide the collapse regime"
    # No stagnation stop: the patience sweep never reached a plateau at n=100.
    assert ht.PATIENCE is None


def test_search_fp_ban_is_respected():
    """With fp=0 no returned permutation may have a fixed point."""
    A = graph(30, 0.3, 6)
    for ct in ("all", "mixture", "degree"):
        state, _ = guided_tabu(A, centrality_type=ct, runs=2, seed=1, fp=0,
                               iterations=300, candidate_fraction=0.4,
                               weights={c: 1.0 for c in CENTRALITIES})
        assert not any(i == v for i, v in enumerate(state))


def test_patience_stops_early_and_reports_it():
    """A stalled run stops, and `stats` says how much of the budget it used."""
    A = graph(20, 0.3, 11)
    stats = {}
    state, e = robust_tabu(A, iterations=100000, runs=1, seed=5, fp=0,
                           patience=500, stats=stats)
    assert stats["iterations_offered"] == 100000
    assert stats["iterations_used"] < 100000
    assert e == pytest.approx(score_from_scratch(A, state))


def test_patience_never_beats_the_uncapped_run():
    """Stopping only discards barren iterations, so it cannot find more."""
    A = graph(30, 0.3, 12)
    _, stopped = robust_tabu(A, iterations=4000, runs=2, seed=7, fp=0,
                             patience=1000)
    _, full = robust_tabu(A, iterations=4000, runs=2, seed=7, fp=0)
    assert stopped >= full - 1e-12


def test_patience_of_the_full_budget_changes_nothing():
    """`patience >= iterations` can never trigger, so the run is stock Ro-TS."""
    A = graph(25, 0.4, 13)
    kw = dict(iterations=800, runs=2, seed=3, fp=0)
    a_state, a = robust_tabu(A, patience=800, **kw)
    b_state, b = robust_tabu(A, **kw)
    assert a_state == b_state and a == b


def test_stats_accumulate_over_runs():
    """`iterations_used` sums the runs; `iterations_offered` is runs x cap."""
    A = graph(20, 0.3, 14)
    stats = {}
    robust_tabu(A, iterations=300, runs=3, seed=2, fp=0, stats=stats)
    assert stats["iterations_offered"] == 900
    assert stats["iterations_used"] == 900


def test_guided_arms_report_stats_too():
    """The guided arms sum the same counters, `all` over its four centralities."""
    for ct in ("all", "degree"):
        stats = {}
        A = graph(20, 0.3, 15)
        guided_tabu(A, centrality_type=ct, iterations=200, runs=4, seed=1, fp=0,
                    candidate_fraction=0.5, stats=stats)
        assert stats["iterations_offered"] == 800
        assert stats["iterations_used"] == 800


def test_patience_is_pinned_not_suggested(monkeypatch):
    """`patience` reaches the pickle from the environment, never from the sampler."""
    sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "scripts"))
    import hyperopt_tabu as ht

    class Trial:
        def __init__(self):
            self.asked = []

        def suggest_float(self, name, lo, hi, log=False):
            self.asked.append(name)
            return lo

        def suggest_int(self, name, lo, hi, log=False):
            self.asked.append(name)
            return lo

    monkeypatch.setattr(ht, "PATIENCE", 5000)
    t = Trial()
    params = ht.suggest(t)
    assert params["patience"] == 5000
    assert "patience" not in t.asked


def test_bias_strength_zero_reduces_to_plain_tabu():
    """The bias channel is off at strength 0, exactly.

    The mask channel has the same guarantee at candidate_fraction=1.0. Both
    matter for the ablation: if the guided arm did not reduce to the plain one
    at the null setting, a difference between the arms could come from the
    plumbing rather than from the guidance.
    """
    A = graph(40, 0.3, seed=3)
    plain = robust_tabu(A, iterations=1500, runs=2, seed=11)
    guided = guided_tabu(A, iterations=1500, runs=2, seed=11,
                         centrality_type="degree", guidance_mode="bias",
                         bias_strength=0.0)
    assert guided[1] == plain[1]
    assert list(guided[0]) == list(plain[0])


def test_bias_leaves_the_reported_score_exact():
    """Biasing the ranking must not bias the score that is reported.

    `robust_tabu` recomputes S' from scratch for the permutation it returns and
    raises on any disagreement with the incremental bookkeeping, so a bias that
    leaked into the objective rather than the move choice would fail there.
    """
    A = graph(40, 0.3, seed=4)
    state, s = guided_tabu(A, iterations=1500, runs=2, seed=5,
                           centrality_type="degree", guidance_mode="bias",
                           bias_strength=0.75)
    n = A.shape[0]
    fps = sum(1 for i, v in enumerate(state) if i == v)
    assert s == pytest.approx(sprime(cost(A, state), n, fps))
