"""Harness metric primitives — these are implemented from Phase 0."""
import numpy as np

from src import evaluate as ev


def test_log_loss_matches_coin_flip_baseline():
    y = np.array([0, 1, 0, 1])
    p = np.full((4, 2), 0.5)
    assert abs(ev.log_loss(y, p) - ev.COIN_FLIP_LOGLOSS) < 1e-12


def test_log_loss_rewards_confident_correct():
    y = np.array([0, 1])
    good = np.array([[0.9, 0.1], [0.1, 0.9]])
    bad = np.array([[0.1, 0.9], [0.9, 0.1]])
    assert ev.log_loss(y, good) < ev.log_loss(y, bad)


def test_brier_binary_coin_flip_matches_baseline():
    y = np.array([0, 1, 0, 1])
    p = np.full(4, 0.5)
    assert abs(ev.brier_binary(y, p) - ev.COIN_FLIP_BRIER) < 1e-12


def test_brier_multiclass_coin_flip_two_classes_is_half():
    y = np.array([0, 1, 0, 1])
    p = np.full((4, 2), 0.5)
    assert abs(ev.brier_multiclass(y, p) - 0.5) < 1e-12


def test_ece_zero_for_perfect_calibration():
    p = np.array([0.0, 0.0, 1.0, 1.0])
    y = np.array([0, 0, 1, 1])
    assert ev.expected_calibration_error(y, p, n_bins=10) == 0.0


def test_bootstrap_diff_detects_a_real_improvement():
    rng = np.random.default_rng(0)
    n = 400
    y = rng.integers(0, 2, n)
    match_ids = rng.integers(0, 40, n)
    # champion = coin flip; challenger = slightly informed
    champ = np.full((n, 2), 0.5)
    chal = np.full((n, 2), 0.5)
    chal[np.arange(n), y] = 0.6
    chal[np.arange(n), 1 - y] = 0.4
    out = ev.bootstrap_metric_diff(ev.log_loss, y, chal, champ, match_ids,
                                   seed=1, n_resamples=300)
    assert out["delta"] < 0
    assert out["excludes_zero"] and out["favours_challenger"]


def test_bootstrap_diff_rejects_noise():
    rng = np.random.default_rng(2)
    n = 400
    y = rng.integers(0, 2, n)
    match_ids = rng.integers(0, 40, n)
    champ = np.full((n, 2), 0.5)
    chal = champ.copy()
    out = ev.bootstrap_metric_diff(ev.log_loss, y, chal, champ, match_ids,
                                   seed=3, n_resamples=300)
    assert not out["excludes_zero"]
