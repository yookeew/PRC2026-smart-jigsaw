"""Synthetic tests for the BTS zero-spike scan: one planted copy station, clean others."""
import os
import sys

import numpy as np
import polars as pl

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
import bts_scan  # noqa: E402
from swapstats import bh_qvalues, loo_betabinom, zero_spike, zero_spike_batch  # noqa: E402


def _station(rng, n, copy_frac=0.0, early_scale=4.0, early_frac=0.6):
    # early side decays toward 0 (scale varies by station), cliff after 0, long right tail
    early = -np.floor(rng.gamma(2.0, early_scale, size=int(n * early_frac)))  # <= 0
    late = np.ceil(rng.exponential(25.0, size=n - early.size))                # >= 1
    d = np.concatenate([early, late])
    k = int(copy_frac * n)
    if k:
        idx = rng.choice(n, k, replace=False)
        d[idx] = 0
    return d.astype(int)


PLANTED = ("A02", "X2")


def _frame(seed=0):
    rng = np.random.default_rng(seed)
    rows = []
    for cr in ("X1", "X2", "X3"):
        for k in range(8):
            ap = f"A{k:02d}"
            frac = 0.05 if (ap, cr) == PLANTED else 0.0
            d = _station(rng, int(rng.integers(3000, 20000)), frac,
                         early_scale=rng.uniform(2.5, 6.0), early_frac=rng.uniform(0.4, 0.7))
            rows.append(pl.DataFrame({"airport": ap, "carrier": cr,
                                      "month": rng.integers(1, 13, d.size).astype(np.int32),
                                      "d": d.astype(np.int32)}))
    return pl.concat(rows)


def _flags(res, col):
    f = res.filter(col)
    return set(zip(f["airport"], f["carrier"]))


def test_planted_copy_found_by_main_and_fit():
    found_by_fit = 0
    for seed in range(3):
        res = bts_scan.scan(_frame(seed), "DEP")
        # main (peer) test: exactly the planted station, every seed
        assert _flags(res, "flag") == {PLANTED}, (seed, _flags(res, "flag"))
        # fit cross-check: never a false flag; it is less powerful (seed 2 plants into a
        # wide early side, ratio 1.25 < 1.3 gate) so it need not catch every plant
        assert _flags(res, "flag_fit") <= {PLANTED}, (seed, _flags(res, "flag_fit"))
        found_by_fit += PLANTED in _flags(res, "flag_fit")
    assert found_by_fit >= 2


def test_loo_betabinom_null_calibration():
    # no planted effect: p-values roughly uniform, nothing survives BH at 0.01
    rng = np.random.default_rng(5)
    n = rng.integers(300, 5000, 400)
    p = rng.beta(30, 270, 400)
    x = rng.binomial(n, p)
    g = np.repeat(np.arange(20), 20)
    r = loo_betabinom(x, n, g)
    assert np.nanmean(r["p"] < 0.05) < 0.10
    assert np.nansum(bh_qvalues(r["p"]) < 0.01) == 0


def test_batch_matches_scalar():
    rng = np.random.default_rng(1)
    M = rng.poisson(200, size=(5, 12)).astype(float)
    b = zero_spike_batch(M)
    for i in range(5):
        s = zero_spike(M[i])
        assert np.isclose(s["expected"], b["expected"][i])
        assert np.isclose(s["p"], b["p"][i])


def test_bh():
    p = np.array([0.001, 0.008, 0.039, 0.041, 0.042, 0.06, 0.074, 0.205, 0.212, 0.216])
    q = bh_qvalues(p)
    assert np.isclose(q[0], 0.01) and np.isclose(q[1], 0.04)
    assert np.all(q >= p)


def test_refuses_clamped_column():
    import pytest
    with pytest.raises(SystemExit):
        bts_scan.pick(["DepDelayMinutes"], ["DepDelayMinutes"], "x")
