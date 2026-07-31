"""Search-exposed parameters of the GA/SGGA islands model.

Every value here defaults to the constant that was hardcoded in the submitted
code, so importing this module and changing nothing reproduces the published
behaviour exactly -- including the random number stream, which matters because
the defaults are fed to the same ``rng`` calls in the same order as before.

They are read from the environment once at import rather than passed as
arguments. Two reasons, the same ones that govern ``SYM_GA_MFP`` and the
guided-fitness knobs in ``fitness.py``:

* ``islands()`` starts a ``multiprocessing.Pool``, and its workers re-import
  these modules. An environment variable reaches every worker; a constructor
  argument would have to be threaded through ``islands()``, ``Population``,
  ``Individual`` and every ``run_genetic*.py`` entry point.
* Reading the environment inside ``Population.step`` would put an ``os.environ``
  lookup in the innermost loop of the whole method, which runs millions of
  times per graph.

The consequence to remember is that a value only takes effect in a process that
had the variable set *before* it imported this module, so a search sets them
per subprocess, not per trial inside one process.

``SYM_GA_ISLANDS`` is exposed for completeness but should normally be left at
10: it is simultaneously an algorithm parameter and the size of the worker
pool, so varying it changes both the search behaviour and the job's core
footprint, and the two effects cannot be separated afterwards.
"""

import os


def _float(name, default):
    raw = os.environ.get(name, "")
    try:
        return float(raw)
    except ValueError:
        return default


def _int(name, default):
    raw = os.environ.get(name, "")
    try:
        return int(raw)
    except ValueError:
        return default


# --- genetic.py ------------------------------------------------------------
# Population size per island and number of islands.
N = _int("SYM_GA_N", 90)
ISLANDS = _int("SYM_GA_ISLANDS", 10)
# Crossover probability, and the initial mutation probability. Note PMUT only
# governs the first batch of steps: Population.step overwrites self.pmut with
# (1 - diversity) at the end of every step, so its influence is transient.
PCX = _float("SYM_GA_PCX", 0.1)
PMUT = _float("SYM_GA_PMUT", 0.15)
# Generations between migrations.
STEPS = _int("SYM_GA_STEPS", 100)
# Migrations without improvement before the run gives up, and the period at
# which a stalled run restarts its populations instead of mixing them.
STAGNATION_LIMIT = _int("SYM_GA_STAGNATION", 50)
RESTART_PERIOD = _int("SYM_GA_RESTART_PERIOD", 10)

# --- population.py ---------------------------------------------------------
ELITE_SIZE = _int("SYM_GA_ELITE", 30)
# Probability of picking order_crossover; cyclic_crossover takes the rest.
CX_ORDER_P = _float("SYM_GA_CX_ORDER_P", 0.3)
# Probability that a mutation is an unbiased random swap rather than the
# centrality-guided operator. This is SGGA's second guidance channel, separate
# from the centrality term in the fitness -- at 1.0 the guided mutation is
# switched off entirely while the fitness guidance remains.
RANDOM_MUTATION_P = _float("SYM_GA_RANDOM_MUTATION_P", 0.1)

# --- individual.py ---------------------------------------------------------
TOURNAMENT_SIZE = _int("SYM_GA_TOURNAMENT", 3)


def as_dict():
    """Everything the search can set, for logging alongside a trial."""
    return {
        "N": N,
        "islands": ISLANDS,
        "pcx": PCX,
        "pmut": PMUT,
        "steps": STEPS,
        "stagnation_limit": STAGNATION_LIMIT,
        "restart_period": RESTART_PERIOD,
        "elite_size": ELITE_SIZE,
        "cx_order_p": CX_ORDER_P,
        "random_mutation_p": RANDOM_MUTATION_P,
        "tournament_size": TOURNAMENT_SIZE,
    }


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
