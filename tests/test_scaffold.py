"""Phase 0: every module imports and the config tree is well-formed."""
import importlib

import pytest

MODULES = [
    "src.config", "src.ingest", "src.ratings", "src.features", "src.ball_model",
    "src.simulator", "src.match_model", "src.evaluate", "src.predict",
    "src.update", "src.calibrate",
]


@pytest.mark.parametrize("mod", MODULES)
def test_module_imports(mod):
    importlib.import_module(mod)


def test_base_config_loads_and_has_required_blocks():
    from src.config import load_config
    cfg = load_config()
    for block in ["paths", "data", "splits", "ratings", "ball_model",
                  "simulator", "evaluate", "loop", "drift"]:
        assert block in cfg, f"missing config block: {block}"


def test_team_alias_map_is_consistent():
    from src.config import load_yaml
    t = load_yaml("team_aliases")
    assert len(t["current"]) == 10
    # every alias target is a current franchise
    for target in t["aliases"].values():
        assert target in t["current"], target
    # defunct teams are not smuggled into current
    assert not set(t["defunct"]) & set(t["current"])


def test_paths_resolve_under_repo():
    from src.config import Paths, REPO_ROOT, load_config
    p = Paths.from_config(load_config())
    assert p.lockbox.is_relative_to(REPO_ROOT)
