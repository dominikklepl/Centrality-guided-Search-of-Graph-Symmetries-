"""The tuned GA configuration must actually reach the GA.

The defect these tests guard is not a wrong number, it is a number that never
arrives: the GA reads its parameters from the environment at import time, so a
runner that loads a pickle after importing the GA -- or does not load one at all,
which is what both runners did until 2026-08-07 -- silently runs the shipped
defaults under a "tuned" label.
"""

import os
import pickle
import subprocess
import sys

import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.utils import ga_params

ALL_VARS = list(ga_params.ENV_NAMES.values()) + list(ga_params.GUIDED_ENV_NAMES.values())


@pytest.fixture
def clean_env(monkeypatch):
    """No SYM_GA_* set, so "already in the environment" means the loader put it there."""
    for var in ALL_VARS:
        monkeypatch.delenv(var, raising=False)


def write_pickle(tmp_path, params, name="best_params.pkl"):
    path = tmp_path / name
    path.write_bytes(pickle.dumps(params))
    return str(path)


def test_env_map_matches_params_module():
    """`ga_params.ENV_NAMES` duplicates `params.ENV_NAMES` deliberately.

    It cannot import it -- that would read the environment before the loader has
    written to it -- so the copy is checked here instead. Importing `params` is
    safe in a test process that runs no GA.
    """
    from src.genetic_algorithm import params

    assert ga_params.ENV_NAMES == params.ENV_NAMES


def test_guided_env_names_are_read_by_fitness():
    """The two guided knobs exist under exactly these names in fitness.py."""
    fitness_py = os.path.join(os.path.dirname(os.path.dirname(
        os.path.abspath(ga_params.__file__))), "genetic_algorithm", "fitness.py")
    src = open(fitness_py).read()
    for var in ga_params.GUIDED_ENV_NAMES.values():
        assert var in src, f"{var} is not read by fitness.py"


def test_missing_pickle_warns_and_returns_empty(tmp_path, capsys):
    applied = ga_params.apply_tuned_ga_params(
        "ga_cg", path=str(tmp_path / "absent.pkl"))
    assert applied == {}
    assert "UNTUNED" in capsys.readouterr().out


def test_applies_every_key_and_formats_ints(tmp_path, clean_env):
    """A resolved_params pickle sets every SYM_GA_* the GA will read."""
    path = write_pickle(tmp_path, {
        "N": 90, "islands": 10, "pcx": 0.123, "pmut": 0.234, "steps": 100,
        "stagnation_limit": 50, "restart_period": 10, "elite_size": 27.0,
        "cx_order_p": 0.3, "random_mutation_p": 0.05, "tournament_size": 4,
        "mismatch_norm": "pairs", "guidance_weight": 0.75,
    })

    applied = ga_params.apply_tuned_ga_params("ga_cg", path=path)

    assert applied["guidance_weight"] == 0.75
    assert os.environ["SYM_GA_PCX"] == "0.123"
    assert os.environ["SYM_GA_MISMATCH_NORM"] == "pairs"
    assert os.environ["SYM_GA_GUIDANCE_WEIGHT"] == "0.75"
    # 27.0 must arrive as "27": params._int does int(raw), which raises on "27.0".
    assert os.environ["SYM_GA_ELITE"] == "27"
    assert set(applied) == set(ga_params.ENV_NAMES) | set(ga_params.GUIDED_ENV_NAMES)


def test_elite_frac_is_resolved_when_the_count_is_absent(tmp_path, clean_env):
    path = write_pickle(tmp_path, {"N": 90, "elite_frac": 30 / 90})
    ga_params.apply_tuned_ga_params("ga", path=path)
    assert os.environ["SYM_GA_ELITE"] == "30"


def test_plain_arm_ignores_the_guided_knobs(tmp_path, clean_env, capsys):
    """GA has no guidance term, so a stray guided key must not be applied."""
    path = write_pickle(tmp_path, {"pcx": 0.2, "guidance_weight": 3.0})

    applied = ga_params.apply_tuned_ga_params("ga", path=path)

    assert "guidance_weight" not in applied
    assert "SYM_GA_GUIDANCE_WEIGHT" not in os.environ
    assert "no SYM_GA_* mapping" in capsys.readouterr().out


def test_explicit_environment_wins(tmp_path, clean_env, monkeypatch):
    """A sweep pinning one axis is not overruled by the pickle."""
    path = write_pickle(tmp_path, {"pcx": 0.2, "guidance_weight": 3.0})
    monkeypatch.setenv("SYM_GA_GUIDANCE_WEIGHT", "0")

    applied = ga_params.apply_tuned_ga_params("ga_cg", path=path)

    assert "guidance_weight" not in applied
    assert os.environ["SYM_GA_GUIDANCE_WEIGHT"] == "0"
    assert applied["pcx"] == 0.2


def test_unknown_variant():
    with pytest.raises(ValueError):
        ga_params.apply_tuned_ga_params("genetic_centrality")


def test_params_module_reads_what_the_loader_wrote(tmp_path):
    """End to end, in a fresh process: loader first, then the GA import.

    This is the property the runners depend on and the one that was broken -- a
    same-process assertion cannot show it, because `params` is already imported
    here.
    """
    path = write_pickle(tmp_path, {
        "pcx": 0.321, "elite_size": 11, "tournament_size": 5,
        "mismatch_norm": "pairs", "guidance_weight": 0.5})

    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    code = (
        "import sys; sys.path.insert(0, %r)\n"
        "from src.utils.ga_params import apply_tuned_ga_params\n"
        "apply_tuned_ga_params('ga_cg', verbose=False, path=%r)\n"
        "from src.genetic_algorithm import params\n"
        "from src.genetic_algorithm import fitness\n"
        "print(params.PCX, params.ELITE_SIZE, params.TOURNAMENT_SIZE,"
        " fitness._MISMATCH_NORM, fitness._GUIDANCE_WEIGHT)\n" % (root, path)
    )
    env = {k: v for k, v in os.environ.items() if k not in ALL_VARS}
    out = subprocess.run([sys.executable, "-c", code], capture_output=True,
                         text=True, env=env, cwd=root)
    assert out.returncode == 0, out.stderr
    assert out.stdout.split() == ["0.321", "11", "5", "pairs", "0.5"]


def test_runners_load_before_importing_the_ga():
    """The call site must sit above the GA import, or it does nothing.

    Checked as source order rather than behaviour because the failure is silent:
    both orders import and run, and only one of them is tuned.
    """
    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    for runner, variant in (("run_genetic.py", "ga"),
                            ("run_genetic_centrality.py", "ga_cg")):
        lines = open(os.path.join(root, runner)).read().splitlines()
        call = next(i for i, l in enumerate(lines)
                    if l.startswith("apply_tuned_ga_params(")
                    and variant in l)
        ga_import = next(i for i, l in enumerate(lines)
                         if l.startswith("from src.genetic_algorithm"))
        assert call < ga_import, f"{runner}: tuned params applied after the GA import"
