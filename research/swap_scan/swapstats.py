"""Shared statistics for the swap scanners (BTS station scan + PRC swap scan).

Everything here is pure numpy/scipy so it can be unit-tested on synthetic data.
"""
from __future__ import annotations

import numpy as np
from scipy import stats

# ---------------------------------------------------------------------------
# Multiple testing
# ---------------------------------------------------------------------------


def bh_qvalues(p: np.ndarray) -> np.ndarray:
    """Benjamini-Hochberg adjusted p-values (q-values). NaN p-values stay NaN."""
    p = np.asarray(p, dtype=float)
    q = np.full_like(p, np.nan)
    ok = ~np.isnan(p)
    pv = p[ok]
    n = pv.size
    if n == 0:
        return q
    order = np.argsort(pv)
    ranked = pv[order] * n / np.arange(1, n + 1)
    ranked = np.minimum.accumulate(ranked[::-1])[::-1]
    out = np.empty(n)
    out[order] = np.minimum(ranked, 1.0)
    q[ok] = out
    return q


def poisson_upper_p(observed, expected) -> np.ndarray:
    """P(Poisson(expected) >= observed), vectorised."""
    observed = np.asarray(observed, dtype=float)
    expected = np.asarray(expected, dtype=float)
    return stats.poisson.sf(observed - 1, expected)


# ---------------------------------------------------------------------------
# Zero-spike test (BTS): is the count at delay 0 too high for the early-side curve?
# ---------------------------------------------------------------------------

FIT_MINUTES = np.arange(-8, 0)  # -8..-1
ALL_MINUTES = np.arange(-8, 4)  # -8..+3


def zero_spike(counts: np.ndarray) -> dict:
    """counts: length-12 array for minutes -8..+3.

    Fit c[m] ~ a + b*m + q*m^2 on m=-8..-1; expected = max(a, 1) (the curve at 0).
    """
    counts = np.asarray(counts, dtype=float)
    assert counts.shape == (12,), counts.shape
    r = zero_spike_batch(counts[None, :])
    return {k: (v[0].item() if hasattr(v[0], "item") else v[0]) for k, v in r.items()}


def _design(lo: int) -> np.ndarray:
    m = np.arange(lo, 0)
    return np.vstack([np.ones(m.size), m, m**2]).T


_X = _design(-8)
LEVERAGE_0 = float(np.linalg.inv(_X.T @ _X)[0, 0])  # Var(a_hat) / sigma^2 for -8..-1 (~1.95)


def leverage_at_0(lo: int) -> float:
    X = _design(lo)
    return float(np.linalg.inv(X.T @ X)[0, 0])


def zero_spike_batch(count_matrix: np.ndarray, lo: int = -8) -> dict[str, np.ndarray]:
    """Vectorised zero-spike test over rows of an (n, 12) matrix of counts at -8..+3.

    The quadratic is fit on m = lo..-1 (lo = -8 default; -6 for the sensitivity run).
    Two p-values:
      p_poisson : P(Poisson(expected) >= c0)  -- the literal spec; treats the
                  extrapolated curve as exact.
      p         : one-sided normal test with Var = expected + sigma^2 * h0, where
                  sigma^2 = max(residual MSE of the quadratic, mean c[-3..-1])
                  and h0 is the leverage of m=0. This adds the uncertainty of
                  extrapolating the quadratic one step outside its fit range,
                  which dominates when the early side is humped (carriers that
                  routinely push back 3-5 min early).
    """
    C = np.asarray(count_matrix, dtype=float)
    X = _design(lo)
    k = X.shape[0]
    L = C[:, 8 - k:8]
    coef, *_ = np.linalg.lstsq(X, L.T, rcond=None)  # (3, n)
    a, b, q2 = coef
    expected = np.maximum(a, 1.0)
    c0 = C[:, 8]
    cm1 = C[:, 7]
    rss = ((L - (X @ coef).T) ** 2).sum(axis=1)
    h0 = leverage_at_0(lo)
    sigma2 = np.maximum(rss / (k - 3), C[:, 5:8].mean(axis=1))
    var = expected + sigma2 * h0
    z = (c0 - expected) / np.sqrt(var)
    return {
        "z": z,
        "p_poisson": poisson_upper_p(c0, expected),
        "fit_sd": np.sqrt(sigma2 * h0),
        "fit_a": a,
        "fit_b": b,
        "fit_q": q2,
        "c0": c0,
        "c_m1": cm1,
        "expected": expected,
        "ratio": c0 / expected,
        "excess": c0 - expected,
        "p": stats.norm.sf(z),
        "sticks_out": c0 > cm1,
    }


# ---------------------------------------------------------------------------
# Peer-baseline test: is this station's share at 0 high for its carrier?
# ---------------------------------------------------------------------------


def betabinom_rho_mom(x: np.ndarray, n: np.ndarray) -> tuple[float, float]:
    """Pooled share p and intra-class correlation rho by method of moments.

    Var(x_j / n_j) = p(1-p)(1 + (n_j - 1) rho) / n_j. With S = sum n_j (p_j - p)^2,
    E[S] = p(1-p) [ (K-1) + rho (N - sum n_j^2 / N - (K-1)) ].
    """
    x = np.asarray(x, float)
    n = np.asarray(n, float)
    N = n.sum()
    p = x.sum() / N
    K = n.size
    S = (n * (x / n - p) ** 2).sum()
    denom = N - (n**2).sum() / N - (K - 1)
    if p <= 0 or p >= 1 or denom <= 0:
        return p, 0.0
    rho = (S / (p * (1 - p)) - (K - 1)) / denom
    return p, float(np.clip(rho, 0.0, 0.99))


def loo_betabinom(x, n, groups, min_others: int = 5) -> dict[str, np.ndarray]:
    """Leave-one-out beta-binomial upper-tail test of x_i / n_i within its group.

    For each unit i, the baseline share p and overdispersion rho are fit by
    moments on the OTHER units of the same group, so a station cannot dilute
    its own test. P(BetaBinom(n_i, a, b) >= x_i) with a = p(1/rho - 1),
    b = (1-p)(1/rho - 1); binomial if rho == 0. NaN if fewer than min_others peers.
    """
    x = np.asarray(x, float)
    n = np.asarray(n, float)
    groups = np.asarray(groups)
    out = {k: np.full(x.size, np.nan) for k in ("p", "base_share", "rho", "n_peers")}
    for g in np.unique(groups):
        idx = np.flatnonzero(groups == g)
        if idx.size - 1 < min_others:
            out["n_peers"][idx] = idx.size - 1
            continue
        for i in idx:
            oth = idx[idx != i]
            oth = oth[n[oth] > 0]
            p, rho = betabinom_rho_mom(x[oth], n[oth])
            out["base_share"][i] = p
            out["rho"][i] = rho
            out["n_peers"][i] = oth.size
            if n[i] <= 0:
                continue
            if rho <= 1e-9:
                out["p"][i] = stats.binom.sf(x[i] - 1, n[i], p)
            else:
                s = 1.0 / rho - 1.0
                out["p"][i] = stats.betabinom.sf(x[i] - 1, n[i], p * s, (1 - p) * s)
    return out


# ---------------------------------------------------------------------------
# PRC Test A: copies. Is D = label - ref concentrated at one exact offset v?
# ---------------------------------------------------------------------------
NEAR = 3          # +-3 s
RING = (10, 120)  # local background ring, +-10..120 s
MIN_SEP = 13      # candidate offsets closer than this are the same feature (two +-6 s windows)


def _phase_profile(D_sorted: np.ndarray, v: int, hall: np.ndarray) -> np.ndarray:
    """Seconds-within-minute profile of D, leaving out D within v +- RING[1].

    Timestamps here are often whole minutes, or minutes plus +-5 s jitter, so
    D lives on a 60 s comb. A smooth density times this profile is the null
    model for the count at any offset. The window around v is left out so a
    copy at v cannot inflate its own expected count.
    """
    lo = np.searchsorted(D_sorted, v - RING[1], "left")
    hi = np.searchsorted(D_sorted, v + RING[1], "right")
    h = hall - np.bincount(D_sorted[lo:hi] % 60, minlength=60)
    tot = h.sum()
    if tot < 600:  # too little data to estimate a profile: assume uniform seconds
        return np.full(60, 1 / 60)
    return h / tot


def copy_candidates(D_sorted: np.ndarray, top_k: int = 50) -> list[int]:
    """The top_k most frequent D values, each re-centred on the median of D
    within +-6 s (a copy smeared by +-5 s jitter has no single dominant second),
    then kept only if at least MIN_SEP from every candidate already chosen."""
    vals, cnt = np.unique(D_sorted, return_counts=True)
    order = np.argsort(-cnt, kind="stable")
    chosen: list[int] = []
    for i in order:
        v = int(vals[i])
        for _ in range(3):  # re-centre; converges in 1-2 steps on a flat jitter band
            lo = np.searchsorted(D_sorted, v - 6, "left")
            hi = np.searchsorted(D_sorted, v + 6, "right")
            v = int(np.round(np.median(D_sorted[lo:hi])))
        if all(abs(v - c) >= MIN_SEP for c in chosen):
            chosen.append(v)
            if len(chosen) == top_k:
                break
    return chosen


def copy_test(D: np.ndarray, top_k: int = 50) -> list[dict]:
    """Test A over the top_k most frequent offsets of D (int seconds).

    near     = count with |D - v| <= 3
    local    = mean count per second over 10 <= |D - v| <= 120   (the spec's local)
    sharp_spec = near / (7 * local)                               (the spec's sharp)
    expected = ring count redistributed by the seconds-within-minute profile:
               N_ring * sum_{u in near} phi(u) / sum_{u in ring} phi(u)
               (equals 7 * local when seconds are uniform)
    sharp    = near / expected
    p        = P(Poisson(expected) >= near)
    """
    D = np.sort(np.asarray(D, dtype=np.int64))
    n = D.size
    if n == 0:
        return []
    hall = np.bincount(D % 60, minlength=60)
    out = []
    for v in copy_candidates(D, top_k):
        def cnt(a, b):
            return int(np.searchsorted(D, b, "right") - np.searchsorted(D, a, "left"))
        near = cnt(v - NEAR, v + NEAR)
        ring_n = cnt(v - RING[1], v - RING[0]) + cnt(v + RING[0], v + RING[1])
        ring_len = 2 * (RING[1] - RING[0] + 1)
        local = ring_n / ring_len
        phi = _phase_profile(D, v, hall)
        u_near = np.arange(v - NEAR, v + NEAR + 1)
        u_ring = np.concatenate([np.arange(v - RING[1], v - RING[0] + 1), np.arange(v + RING[0], v + RING[1] + 1)])
        s_near, s_ring = phi[u_near % 60].sum(), phi[u_ring % 60].sum()
        expected = ring_n * s_near / s_ring if s_ring > 0 else 0.0
        exp_floor = max(expected, 0.5)
        # same thing over +-6 s: catches a copy smeared by +-5 s timestamp jitter
        near6 = cnt(v - 6, v + 6)
        exp6 = ring_n * phi[np.arange(v - 6, v + 7) % 60].sum() / s_ring if s_ring > 0 else 0.0
        out.append({
            "offset_s": v, "near": near, "ring": ring_n, "local": local,
            "sharp_spec": near / (7 * local) if local > 0 else np.inf,
            "expected": expected, "sharp": near / exp_floor,
            "excess": near - expected, "share": (near - expected) / n, "n": n,
            "excess6": near6 - exp6, "share6": (near6 - exp6) / n, "share6_raw": near6 / n,
            "p": float(stats.poisson.sf(near - 1, exp_floor)),
        })
    return out


# ---------------------------------------------------------------------------
# PRC Test B: shifts. Does the main hump reappear displaced by +-1h, 2h, 24h?
# ---------------------------------------------------------------------------
SHIFTS = (-86400, -7200, -3600, 3600, 7200, 86400)
FLANK_GAP, FLANK_W = 3, 20  # background flanks: 3..23 bins either side of the shifted window
W_MAX = 20
BG_DEG = 2  # polynomial degree of the smooth background in the shift fit
PEAK_ONLY = True  # template = main hump over +-W only; smooth tails go to the polynomial


def _median_filter(x: np.ndarray, k: int = 5) -> np.ndarray:
    pad = k // 2
    xp = np.pad(x, pad, mode="edge")
    return np.median(np.lib.stride_tricks.sliding_window_view(xp, k), axis=1)


def hump(D: np.ndarray, span_bins: int = 1600) -> tuple[np.ndarray, int, int, int]:
    """60 s histogram of D around its main hump.

    Returns (hist, origin_bin, peak_index, W): hist[i] counts bin origin_bin + i;
    the peak is found on a 5-bin median filter so a one-bin copy spike cannot
    pose as the hump; W = 2 x the half-width at half maximum of the filtered
    histogram (wider side), clipped to [3, W_MAX]. W describes the peak, not
    the tails: a broad skewed hump (pushback delay) would otherwise push W so
    wide that the shifted window sits on the main hump's own tail.
    """
    b = np.floor_divide(np.asarray(D, dtype=np.int64), 60)
    med = int(np.median(b))
    lo, hi = med - 3 * 1440, med + 3 * 1440  # +-3 days around the median
    bb = b[(b >= lo) & (b <= hi)]
    h0 = np.bincount(bb - lo, minlength=hi - lo + 1).astype(float)
    sm = _median_filter(h0, 5)
    pk = int(np.argmax(sm))
    thr = 0.5 * sm[pk]
    left = pk
    while left > 0 and sm[left - 1] >= thr and pk - left < W_MAX:
        left -= 1
    right = pk
    while right < sm.size - 1 and sm[right + 1] >= thr and right - pk < W_MAX:
        right += 1
    W = int(np.clip(2 * max(pk - left, right - pk), 3, W_MAX))
    peak_bin = lo + pk
    origin = peak_bin - span_bin_guard(span_bins)
    hist = np.zeros(2 * span_bin_guard(span_bins) + 1)
    sel = (b >= origin) & (b < origin + hist.size)
    hist += np.bincount(b[sel] - origin, minlength=hist.size)
    return hist, origin, peak_bin - origin, W


def span_bin_guard(span_bins: int) -> int:
    return max(span_bins, max(abs(s) for s in SHIFTS) // 60 + W_MAX + FLANK_GAP + FLANK_W + 5)


def shift_test(D: np.ndarray, shifts=SHIFTS) -> list[dict]:
    """Test B. For each shift s (k = s/60 bins), fit the region around the
    shifted window, R = peak + k +- (W + FLANK_GAP + FLANK_W), as

        h(b) = poly_BG_DEG(b - peak - k) + w * T(b - k)

    where T is the main hump's own histogram over peak +- W and zero outside
    (PEAK_ONLY). A fraction of rows displaced by s reproduces the hump's peak
    at peak + k, which a smooth polynomial cannot; smooth tails (the main
    distribution's own, or the shifted copy's) go to the polynomial. w then
    estimates (shifted rows) / (unshifted rows) ~= the shifted share.
    Weighted least squares with Poisson weights 1/max(h, 1); the SE of w is
    inflated by sqrt(max(1, chi2/dof)). On a convex tail the quadratic runs high
    under the window, so w is biased low (about -1.5% of rows on a skewed
    delay hump in the synthetic tests): conservative, never a false shift.
    Also reported: window / background counts over peak + k +- W and the
    correlation of (window - background) with the main hump over +-W.
    """
    D = np.asarray(D, dtype=np.int64)
    n = D.size
    if n < 100:
        return []
    hist, origin, pk, W = hump(D)
    H = hist[pk - W: pk + W + 1]
    R = W + FLANK_GAP + FLANK_W
    out = []
    for s in shifts:
        k = s // 60
        c = pk + k
        y = hist[c - R: c + R + 1]
        tmpl = hist[pk - R: pk + R + 1].copy()
        if PEAK_ONLY:
            tmpl[: R - W] = 0
            tmpl[R + W + 1:] = 0
        x = np.arange(-R, R + 1, dtype=float) / R
        X = np.vstack([x**d for d in range(BG_DEG + 1)] + [tmpl]).T
        wts = 1.0 / np.maximum(y, 1.0)
        Xw = X * np.sqrt(wts)[:, None]
        yw = y * np.sqrt(wts)
        coef, *_ = np.linalg.lstsq(Xw, yw, rcond=None)
        resid = yw - Xw @ coef
        dof = max(y.size - X.shape[1], 1)
        disp = max(1.0, float(resid @ resid) / dof)
        try:
            cov = np.linalg.inv(Xw.T @ Xw) * disp
            se_w = float(np.sqrt(cov[-1, -1]))
        except np.linalg.LinAlgError:
            se_w = np.inf
        w = float(coef[-1])
        z = w / se_w if se_w > 0 and np.isfinite(se_w) else 0.0
        mid = slice(R - W, R + W + 1)
        bg = (X[:, :-1] @ coef[:-1])[mid]
        win = y[mid]
        dw = win - bg
        corr = float(np.corrcoef(dw, H)[0, 1]) if dw.std() > 0 and H.std() > 0 else 0.0
        out.append({"offset_s": int(s), "W_bins": W, "peak_offset_s": int((origin + pk) * 60),
                    "window": float(win.sum()), "background": float(bg.sum()), "excess": float(dw.sum()),
                    "share": w, "share_se": se_w, "dispersion": disp, "corr": corr, "z": z,
                    "p": float(stats.norm.sf(z)), "n": n})
    return out
