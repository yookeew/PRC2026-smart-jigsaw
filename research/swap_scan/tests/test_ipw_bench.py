"""The hole estimator recovers a planted delay-dependent copy probability when the
peer shape is right, and returns ~0 for flat copying."""
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
import ipw_bench as ib  # noqa: E402


def _delays(rng, n):
    # minutes: some early pushbacks, mode just after 0, long right tail
    return np.concatenate([-rng.gamma(2, 2, n // 5), rng.gamma(1.3, 9, n - n // 5)]) * 60


def _uncopied(rng, d_s, par):
    pi = ib.pi_profile(d_s / 60, **par)
    keep = rng.random(d_s.size) >= pi
    d = d_s[keep]
    return d[np.abs(d) >= ib.ECHO_S]


def test_hole_estimator_recovers_planted_pi():
    rng = np.random.default_rng(0)
    peer = _delays(rng, 600_000)
    own = _uncopied(rng, _delays(rng, 300_000), ib.SCENARIOS["hsv"])
    pi_hat, edges = ib.estimate_pi(own, peer[np.abs(peer) >= ib.ECHO_S])
    mid = edges[:-1] + 0.5
    truth = ib.pi_profile(mid, **ib.SCENARIOS["hsv"])
    sel = (mid > 1) & (mid < 10)
    assert np.max(np.abs(pi_hat[sel] - truth[sel])) < 0.08


def test_hole_estimator_flat_is_near_zero():
    rng = np.random.default_rng(1)
    peer = _delays(rng, 600_000)
    own = _uncopied(rng, _delays(rng, 300_000), ib.SCENARIOS["flat"])
    pi_hat, _ = ib.estimate_pi(own, peer[np.abs(peer) >= ib.ECHO_S])
    assert pi_hat.max() < 0.08
