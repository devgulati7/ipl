"""R6 enforcement: same seed + same code => identical numbers."""
import numpy as np

from src.config import load_config, rng_from, seed_everything


def _draw():
    import random
    return [random.random(), float(np.random.rand())]


def test_seed_everything_is_reproducible():
    seed_everything(20270412)
    a = _draw()
    seed_everything(20270412)
    b = _draw()
    assert a == b


def test_seed_everything_differs_by_seed():
    seed_everything(1)
    a = _draw()
    seed_everything(2)
    b = _draw()
    assert a != b


def test_rng_from_is_reproducible_and_order_independent():
    r1 = rng_from(20270412, "simulator", 7)
    r2 = rng_from(20270412, "simulator", 7)
    assert np.array_equal(r1.random(5), r2.random(5))

    # a different salt gives an independent stream
    other = rng_from(20270412, "bootstrap", 7)
    assert not np.array_equal(rng_from(20270412, "simulator", 7).random(5),
                              other.random(5))


def test_config_has_a_seed():
    cfg = load_config()
    assert isinstance(cfg["seed"], int)


def test_rng_from_string_salt_is_process_stable():
    """Guards against Python's per-process hash randomisation leaking into RNG
    streams (the bug that broke R6 in Phase 2). These are golden values — if
    they change, determinism of every bootstrap/simulation changed too."""
    got = rng_from(20270412, "bootstrap", 1000).random(3)
    assert np.allclose(got, [0.43148064454917345, 0.17631170037488475,
                             0.6450654268764084]), got

