"""Synthetic tests for the PRC swap scanner.

Four airports, DEP, one year:
  CLN1 clean, second-resolution block times
  CLN2 clean, block = whole minute + uniform -5..+5 s jitter (the comb some real airports have)
  CPY1 15% of block times copied from SCHED (with the same jitter)
  SHF1 10% of block times shifted by +3600 s
Both plants must be found and nothing flagged at the clean airports.
"""
import os
import sys

import numpy as np
import polars as pl

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
import prc_scan  # noqa: E402
from swapstats import copy_test, shift_test  # noqa: E402

REFS = ["MVT_TIME_UTC_mvt", "SCHED_TIME_UTC_mvt", "EOBT_1_flt"]


def _airport(rng, apt, n, jitter=False, copy_frac=0.0, shift_frac=0.0, shift_s=3600):
    t0 = 1_735_689_600  # 2025-01-01
    sched = t0 + 60 * rng.integers(0, 365 * 1440, n)                     # whole minutes
    pushback_delay = np.round(rng.gamma(1.5, 600, n)).astype(np.int64)    # s
    taxi = np.round(rng.gamma(6.0, 100, n)).astype(np.int64)              # s
    block = sched + pushback_delay
    if jitter:
        block = 60 * np.round(block / 60).astype(np.int64) + rng.integers(-5, 6, n)
    mvt = block + taxi
    eobt = sched + 60 * rng.integers(-2, 3, n)
    if copy_frac:
        k = rng.random(n) < copy_frac
        block[k] = sched[k] + (rng.integers(-5, 6, k.sum()) if jitter else 0)
    if shift_frac:
        k = rng.random(n) < shift_frac
        block[k] += shift_s
    return pl.DataFrame({"apt": apt, "phase": "DEP", "year": 2025,
                         "BLOCK_TIME_UTC_mvt": block, "MVT_TIME_UTC_mvt": mvt,
                         "SCHED_TIME_UTC_mvt": sched, "EOBT_1_flt": eobt})


def _frame(seed=0):
    rng = np.random.default_rng(seed)
    return pl.concat([
        _airport(rng, "CLN1", 60000),
        _airport(rng, "CLN2", 60000, jitter=True),
        _airport(rng, "CPY1", 60000, jitter=True, copy_frac=0.15),
        _airport(rng, "SHF1", 60000, shift_frac=0.10),
    ])


def test_plants_found_no_false_flags():
    for seed in range(2):
        res = prc_scan.scan_frame(_frame(seed), refs=REFS)
        f = res.filter("flag")
        assert set(f["apt"].unique()) <= {"CPY1", "SHF1"}, f.select("apt", "ref", "test", "offset_s")
        cp = f.filter((pl.col("apt") == "CPY1") & (pl.col("ref") == "SCHED") & (pl.col("test") == "copy")
                      & (pl.col("offset_s").abs() <= 6))
        assert cp.height >= 1
        assert 0.10 < cp["share6"].max() < 0.20, cp["share6"].max()
        sh = f.filter((pl.col("apt") == "SHF1") & (pl.col("test") == "shift") & (pl.col("offset_s") == 3600))
        assert set(sh["ref"]) == {"MVT", "SCHED", "EOBT_1"}  # a label shift shows against every reference
        assert np.allclose(sh["share"].to_numpy(), 0.10, atol=0.02)


def test_comb_is_not_a_copy():
    # the literal spec's sharp would call comb teeth copies; the profile-aware sharp must not
    rng = np.random.default_rng(3)
    D = (60 * np.round(rng.normal(900, 400, 200000) / 60) + rng.integers(-5, 6, 200000)).astype(np.int64)
    r = copy_test(D)
    assert max(x["sharp_spec"] for x in r) > 5
    assert max(x["sharp"] for x in r) < 2


def test_shift_no_false_flag_on_broad_hump():
    rng = np.random.default_rng(4)
    D = rng.normal(-4 * 3600, 2 * 3600, 100000).astype(np.int64)  # like block - ARVT_1 (flight duration)
    r = shift_test(D)
    assert not any(x["p"] < 1e-4 and x["corr"] > 0.7 for x in r), r
