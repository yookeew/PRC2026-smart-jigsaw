import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from em import (LgbCfg, Swap, blend, e_step, fit_clean, fit_gate, fit_noise, init_resp,  # noqa: E402
                story_values)


def world(n=20000, seed=0, shift=False):
    """True taxi = 600 + 300 x1 + noise. Operator 1 copies the schedule half the time (or shifts by 1 h)."""
    g = np.random.default_rng(seed)
    x1, op = g.uniform(0, 1, n), g.integers(0, 4, n)
    T = g.integers(0, 10**6, n) * 60.0
    taxi = np.round(600 + 300 * x1 + 60 * g.standard_t(4, n))
    delay = np.round(g.exponential(1500, n) - 300)
    sched = np.round((T - taxi - delay) / 60) * 60
    z = (op == 1) & (g.uniform(size=n) < 0.5)
    y = np.where(z, taxi - 3600 if shift else T - sched + g.integers(-5, 6, n), taxi)
    X = pd.DataFrame(dict(x1=x1, op=op, off=T - sched))
    return X, T, dict(S=sched), y.astype(float), taxi, z


def run_em(X, T, refs, y, swaps, rounds=4):
    cfg = LgbCfg(0.1, 80, 15, 50)
    half = np.arange(y.size) % 2
    r = init_resp(y, T, refs, swaps)
    for _ in range(rounds):
        f, pi = np.empty(y.size), np.empty((y.size, len(swaps) + 1))
        for h in (0, 1):
            a, b = half != h, half == h
            f[b] = fit_clean(cfg, X[a], y[a], r[a, 0], []).predict(X[b])
            pi[b] = fit_gate(cfg, X[a], r[a], [])(X[b])
        r, _ = e_step(y, T, refs, swaps, f, pi, fit_noise(y - f, f, r[:, 0]))
    return r, f, pi


def test_copy_recovered():
    X, T, refs, y, taxi, z = world()
    sw = [Swap("A", "copy", "S", 0, 0.12, 0.9)]
    r, f, pi = run_em(X, T, refs, y, sw)
    assert abs(r[:, 1].mean() - z.mean()) < 0.02
    assert abs(pi[X.op == 1, 1].mean() - 0.5) < 0.05 and pi[X.op != 1, 1].mean() < 0.02
    assert np.sqrt(np.mean((f - (600 + 300 * X.x1)) ** 2)) < 40          # clean model not contaminated
    p = blend(pi, story_values(T, refs, sw, f))
    assert np.sqrt(np.mean((p - y) ** 2)) < np.sqrt(np.mean((f - y) ** 2))


def test_shift_recovered():
    X, T, refs, y, taxi, z = world(shift=True)
    r, f, pi = run_em(X, T, refs, y, [Swap("A", "shift", "S", 3600, 0.1, np.nan)])
    assert ((r[:, 1] > 0.5) == z).mean() > 0.99


def test_no_swap_stays_clean():
    X, T, refs, y, taxi, z = world()
    r, _, pi = run_em(X, T, refs, taxi, [Swap("A", "copy", "S", 0, 0.05, 0.5)])
    assert r[:, 1].mean() < 0.01


def test_missing_reference_never_chosen():
    X, T, refs, y, *_ = world(2000)
    S = refs["S"].copy(); S[:100] = np.nan
    sw = [Swap("A", "copy", "S", 0, 0.1, 0.9)]
    V = story_values(T, dict(S=S), sw, np.full(2000, 700.0))
    p = blend(np.tile([0.2, 0.8], (2000, 1)), V)
    assert np.allclose(p[:100], 700) and not np.isnan(p).any()


def test_two_copies():
    X, T, refs, y, taxi, z = world()
    g = np.random.default_rng(9)
    refs["L"] = refs["S"] + 60.0 * g.integers(5, 60, y.size)
    z2 = (X.op.to_numpy() == 3) & (g.uniform(size=y.size) < 0.3)
    y = np.where(z2, T - refs["L"] - 600, y)
    r, f, pi = run_em(X, T, refs, y, [Swap("A", "copy", "S", 0, 0.12, 0.9), Swap("A", "copy", "L", 600, 0.07, 0.9)])
    assert abs(r[:, 1].mean() - z.mean()) < 0.02 and abs(r[:, 2].mean() - z2.mean()) < 0.02


if __name__ == "__main__":
    for name, fn in [(k, v) for k, v in globals().items() if k.startswith("test_")]:
        fn()
        print("ok", name)
