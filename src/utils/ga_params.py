"""Put the tuned GA configuration into the environment, before the GA is imported.

The GA family is the one method whose parameters do not arrive as arguments.
``src/genetic_algorithm/params.py`` and ``fitness.py`` read ``SYM_GA_*`` once at
import, because the islands model starts its workers with spawn/forkserver:
those workers re-import the modules and inherit the environment, where a
constructor argument would have to be threaded through ``islands()``,
``Population`` and every runner. That design is right for the search -- which
sets the environment per trial and starts a fresh pool -- but it means a runner
that merely loads a pickle changes nothing at all.

So the runners never applied their tuned parameters. Before this module,
``run_genetic.py`` and ``run_genetic_centrality.py`` imported ``islands`` at line
21 and read no pickle anywhere, so every GA result was produced at the shipped
defaults whatever ``hyperparameters/ga{,_cg}_hyperopt/`` contained. This is the
same defect ``run_tabu_centrality.py`` had with the tuned bias: a tuned pickle
nothing consumes is worse
than no pickle, because the table says "tuned".

Call ``apply_tuned_ga_params(...)`` at the top of a runner, *above* the
``from src.genetic_algorithm...`` import. Importing this module is safe there
precisely because it does not import ``params`` -- doing so would freeze the
defaults into ``sys.modules`` and the later GA import would get the stale module
back.

An environment variable already set wins over the pickle, so the sensitivity
sweeps (``pbs/ga_sensitivity.pbs``, ``SYM_GA_GUIDANCE_WEIGHT=0`` to isolate the
mutation channel) keep working unchanged and can pin one axis of a tuned run.
"""

import os
import pickle

from src.utils.experiment_utils import hyperparams_path

#: Duplicated from ``src.genetic_algorithm.params.ENV_NAMES`` rather than
#: imported, for the reason in the module docstring: importing ``params`` here
#: would read the environment before we have written to it.
#: ``tests/test_ga_params.py`` asserts the two agree, so the duplication cannot
#: drift silently.
ENV_NAMES = {
    "N": "SYM_GA_N",
    "islands": "SYM_GA_ISLANDS",
    "pcx": "SYM_GA_PCX",
    "pmut": "SYM_GA_PMUT",
    "steps": "SYM_GA_STEPS",
    "stagnation_limit": "SYM_GA_STAGNATION",
    "restart_period": "SYM_GA_RESTART_PERIOD",
    "elite_size": "SYM_GA_ELITE",
    "cx_order_p": "SYM_GA_CX_ORDER_P",
    "random_mutation_p": "SYM_GA_RANDOM_MUTATION_P",
    "tournament_size": "SYM_GA_TOURNAMENT",
}

#: The two knobs of the guided fitness, which live in ``fitness.py`` rather than
#: ``params.py`` and so are not in ``ENV_NAMES``. ``mismatch_norm`` is the
#: missing-parenthesis axis: ``published`` is the submitted expression, which
#: normalises the mismatch by ``n^2/2`` instead of the pair count and therefore
#: makes the centrality term worth 17% of the objective at n=20 against 1.8% at
#: n=100. The SGGA search treats it as a categorical rather than assuming the
#: fix, so which one the tuned arm uses is a measured outcome -- but only if the
#: runner passes it through, which is this module's whole point.
GUIDED_ENV_NAMES = {
    "mismatch_norm": "SYM_GA_MISMATCH_NORM",
    "guidance_weight": "SYM_GA_GUIDANCE_WEIGHT",
}

#: ``elite_frac`` is what the search samples; ``elite_size`` is what the GA
#: reads, and ``hyperopt_ga.suggest_params`` resolves one into the other before
#: recording ``resolved_params``. A pickle that somehow carries only the fraction
#: is resolved the same way here rather than silently dropped.
_DERIVED = {"elite_frac"}


def _format(value):
    """Environment strings the ``params._int`` / ``_float`` readers accept."""
    if isinstance(value, bool):                     # bool is an int subclass
        raise TypeError("no GA parameter is boolean; refusing to stringify one")
    if isinstance(value, float) and value.is_integer():
        # 90.0 must reach SYM_GA_N as "90": params._int uses int(raw), which
        # raises on "90.0".
        return str(int(value))
    return str(value)


def apply_tuned_ga_params(variant, verbose=True, path=None):
    """Set ``SYM_GA_*`` from ``hyperparameters/{variant}_hyperopt/best_params.pkl``.

    Args:
        variant: ``"ga"`` for the plain arm, ``"ga_cg"`` for SGGA -- the same
            stems ``hyperopt_ga.py`` writes (``cfg.method``), and the reason the
            guided directory is not called ``genetic_centrality``.
        verbose: print what was applied, as the other runners do with their
            ``Loaded optimized hyperparameters`` line.
        path: read this pickle instead of the one ``variant`` names. Only the
            tests pass it -- ``hyperparams_path`` resolves ``SYM_PARAMS_SUFFIX``
            at import, so there is no environment variable a test could set to
            redirect it after the fact.

    Returns:
        The dict that was applied, or ``{}`` when no tuned pickle exists.

    Missing pickle is a warning, not an error: GA and SGGA are reported in V1 at
    the shipped configuration, so the defaults are a defensible arm and a runner
    that refused to start would block reproducing V1. The warning has to be loud
    enough to notice in a log, because the failure mode it guards against is a
    table column labelled "tuned" that isn't.
    """
    if variant not in ("ga", "ga_cg"):
        raise ValueError(f"variant must be 'ga' or 'ga_cg', got {variant!r}")

    path = path or hyperparams_path(variant)
    if not os.path.exists(path):
        if verbose:
            print(f"WARNING: no tuned parameters at {path} -- running the GA at "
                  f"its shipped defaults. Any results are UNTUNED.")
        return {}

    with open(path, "rb") as fh:
        params = pickle.load(fh)

    names = dict(ENV_NAMES)
    if variant == "ga_cg":
        names.update(GUIDED_ENV_NAMES)

    resolved = dict(params)
    if "elite_size" not in resolved and "elite_frac" in resolved:
        resolved["elite_size"] = max(
            1, int(round(resolved["elite_frac"] * resolved.get("N", 90))))

    applied, ignored, preset = {}, [], []
    for key, value in resolved.items():
        if key in _DERIVED:
            continue
        var = names.get(key)
        if var is None:
            ignored.append(key)
            continue
        if var in os.environ:
            # An explicit setting is the sweep pinning an axis; do not overrule it.
            preset.append(f"{key}={os.environ[var]}")
            continue
        os.environ[var] = _format(value)
        applied[key] = value

    if verbose:
        print(f"Loaded optimized hyperparameters ({variant}): {applied}")
        if preset:
            print(f"  environment overrides kept: {', '.join(preset)}")
        if ignored:
            # Not silent: an unknown key means the search and the runner disagree
            # about what the method's parameters are, which is exactly how the
            # tuned bias went missing in the tabu family.
            print(f"  WARNING: pickle keys with no SYM_GA_* mapping, NOT applied: "
                  f"{', '.join(sorted(ignored))}")

    return applied
