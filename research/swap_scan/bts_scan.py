"""Task 1: US BTS station scan for a 'copied schedule' spike at exactly 0 delay.

Station = (airport, operating carrier): ORIGIN for departures, DEST for arrivals.
Uses the SIGNED delay columns only (DepDelay / ArrDelay). DepDelayMinutes /
DEP_DELAY_NEW clamp early flights to 0 and would fabricate the very spike we
are looking for, so they are refused.

Three tests per station (>= 500 flights):
  main  : peer baseline. share0 = c[0] / sum(c[-8..0]) against the same carrier's
          share at its OTHER stations (leave-station-out beta-binomial, overdispersion
          fit by moments on those peers). flag = BH q < 0.01 & c[0] > c[-1].
  fit   : shape test. Quadratic on -8..-1 extrapolated to 0, variance includes the
          extrapolation uncertainty. flag = BH q < 0.01 & c[0] > c[-1] & ratio > 1.3.
  fit6  : same, quadratic on -6..-1 (sensitivity).
  spec  : the literal Poisson version of `fit` (kept for reference only).

Usage:
    python research/swap_scan/bts_scan.py [--data usaBTSdata] [--out research/swap_scan/out/bts]
"""
from __future__ import annotations

import argparse
import glob
import os
import sys

import numpy as np
import polars as pl

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from swapstats import ALL_MINUTES, bh_qvalues, leverage_at_0, loo_betabinom, zero_spike_batch  # noqa: E402

MIN_FLIGHTS = 500
MIN_PEERS = 5
Q_LEVEL = 0.01
RATIO_MIN = 1.3

# accepted names for each logical column (first match wins)
SIGNED = {
    "DEP": ["DEP_DELAY", "DepDelay"],
    "ARR": ["ARR_DELAY", "ArrDelay"],
}
CLAMPED = {"DEP_DELAY_NEW", "DepDelayMinutes", "ARR_DELAY_NEW", "ArrDelayMinutes"}
AIRPORT = {"DEP": ["ORIGIN", "Origin"], "ARR": ["DEST", "Dest"]}
CARRIER = ["OP_UNIQUE_CARRIER", "OP_CARRIER", "Reporting_Airline", "IATA_CODE_Reporting_Airline"]
MONTH = ["MONTH", "Month"]


def pick(cols: list[str], names: list[str], what: str) -> str:
    low = {c.lower(): c for c in cols}
    for n in names:
        if n.lower() in low:
            col = low[n.lower()]
            if col in CLAMPED:
                sys.exit(f"refusing clamped column {col} for {what}")
            return col
    sys.exit(f"no column for {what}; looked for {names}. Do not substitute "
             f"DEP_DELAY_NEW / DepDelayMinutes: they set early flights to 0.")


def load(paths: list[str], phase: str) -> pl.DataFrame:
    """Return one row per flight: airport, carrier, month, d (int minutes)."""
    frames = []
    for p in paths:
        cols = pl.read_csv(p, n_rows=0).columns
        dcol = pick(cols, SIGNED[phase], f"signed {phase} delay")
        acol = pick(cols, AIRPORT[phase], f"{phase} airport")
        ccol = pick(cols, CARRIER, "carrier")
        mcol = pick(cols, MONTH, "month")
        lf = (
            pl.scan_csv(p, infer_schema=False)
            .select(
                pl.col(acol).alias("airport"),
                pl.col(ccol).alias("carrier"),
                pl.col(mcol).cast(pl.Int32).alias("month"),
                pl.col(dcol).cast(pl.Float64, strict=False).alias("delay"),
            )
            .filter(pl.col("delay").is_not_null())
            .with_columns(pl.col("delay").round(0).cast(pl.Int32).alias("d"))
            .drop("delay")
        )
        frames.append(lf)
    return pl.concat(frames).collect()


def count_matrix(df: pl.DataFrame, keys: list[str], lo: int = -8, hi: int = 3
                 ) -> tuple[pl.DataFrame, np.ndarray]:
    """Totals per key group + (n, hi-lo+1) count matrix for minutes lo..hi."""
    totals = df.group_by(keys).agg(pl.len().alias("flights"))
    win = (
        df.filter(pl.col("d").is_between(lo, hi))
        .group_by(keys + ["d"]).agg(pl.len().alias("n"))
        .pivot(on="d", index=keys, values="n")
    )
    mcols = [str(m) for m in range(lo, hi + 1)]
    for c in mcols:
        if c not in win.columns:
            win = win.with_columns(pl.lit(0).alias(c))
    out = totals.join(win, on=keys, how="left").fill_null(0).sort(keys)
    M = out.select(mcols).to_numpy().astype(float)
    return out.select(keys + ["flights"]), M


def scan(df: pl.DataFrame, phase: str) -> pl.DataFrame:
    keys = ["airport", "carrier"]
    base, M = count_matrix(df, keys)
    keep = base["flights"].to_numpy() >= MIN_FLIGHTS
    base, M = base.filter(pl.Series(keep)), M[keep]

    r8 = zero_spike_batch(M, lo=-8)
    r6 = zero_spike_batch(M, lo=-6)
    n0 = M[:, :9].sum(axis=1)  # c[-8..0]
    bb = loo_betabinom(M[:, 8], n0, base["carrier"].to_numpy(), min_others=MIN_PEERS)

    res = base.with_columns(
        pl.lit(phase).alias("phase"),
        *[pl.Series(f"c{m:+d}", M[:, i]).cast(pl.Int64) for i, m in enumerate(ALL_MINUTES)],
        # main: peer baseline
        pl.Series("share0", M[:, 8] / np.maximum(n0, 1)),
        pl.Series("base_share", bb["base_share"]),
        pl.Series("rho", bb["rho"]),
        pl.Series("n_peers", bb["n_peers"]).cast(pl.Int64),
        pl.Series("p_bb", bb["p"]),
        pl.Series("q_bb", bh_qvalues(bb["p"])),
        # cross-check: fit on -8..-1
        pl.Series("expected", r8["expected"]),
        pl.Series("ratio", r8["ratio"]),
        pl.Series("excess", r8["excess"]),
        pl.Series("fit_sd", r8["fit_sd"]),
        pl.Series("z", r8["z"]),
        pl.Series("p", r8["p"]),
        pl.Series("q", bh_qvalues(r8["p"])),
        pl.Series("p_poisson", r8["p_poisson"]),
        pl.Series("q_poisson", bh_qvalues(r8["p_poisson"])),
        pl.Series("fit_a", r8["fit_a"]),
        pl.Series("fit_b", r8["fit_b"]),
        pl.Series("fit_q", r8["fit_q"]),
        # sensitivity: fit on -6..-1
        pl.Series("expected6", r6["expected"]),
        pl.Series("ratio6", r6["ratio"]),
        pl.Series("z6", r6["z"]),
        pl.Series("q6", bh_qvalues(r6["p"])),
        pl.Series("sticks_out", r8["sticks_out"]),
    )
    res = res.with_columns(
        (pl.col("share0") / pl.col("base_share")).alias("share_ratio"),
        ((pl.col("share0") - pl.col("base_share")) * pl.Series(n0)).alias("excess_bb"),
        (pl.col("excess") / pl.col("flights")).alias("excess_share"),
        (pl.col("q") < Q_LEVEL).alias("significant"),
    ).with_columns(
        ((pl.col("q_bb") < Q_LEVEL) & pl.col("sticks_out")).fill_null(False).alias("flag"),
        (pl.col("significant") & pl.col("sticks_out") & (pl.col("ratio") > RATIO_MIN)).alias("flag_fit"),
        ((pl.col("q6") < Q_LEVEL) & pl.col("sticks_out") & (pl.col("ratio6") > RATIO_MIN)).alias("flag_fit6"),
        ((pl.col("q_poisson") < Q_LEVEL) & pl.col("sticks_out") & (pl.col("ratio") > RATIO_MIN)).alias("flag_spec"),
    )
    return res.sort("excess_bb", descending=True, nulls_last=True)


def by_month(df: pl.DataFrame, stations: pl.DataFrame, phase: str) -> pl.DataFrame:
    """Fit test per (station, month) for the given stations."""
    if stations.height == 0:
        return pl.DataFrame()
    sub = df.join(stations.select("airport", "carrier"), on=["airport", "carrier"])
    base, M = count_matrix(sub, ["airport", "carrier", "month"])
    r = zero_spike_batch(M)
    return base.with_columns(
        pl.lit(phase).alias("phase"),
        pl.Series("c+0", M[:, 8]).cast(pl.Int64),
        pl.Series("c-1", M[:, 7]).cast(pl.Int64),
        pl.Series("share0", M[:, 8] / np.maximum(M[:, :9].sum(axis=1), 1)),
        pl.Series("expected", r["expected"]),
        pl.Series("ratio", r["ratio"]),
        pl.Series("excess", r["excess"]),
        pl.Series("p", r["p"]),
    ).with_columns((pl.col("excess") / pl.col("flights")).alias("excess_share"))


def temporal_pattern(mon: pl.DataFrame) -> str:
    """Describe which months carry the spike.

    A month is 'hot' if c[0] > c[-1] and ratio > 1.3. Per-month significance is
    not required: at ~100-300 flights a month the test has little power, and the
    question is the shape over time, not each month's own significance.
    """
    act = mon.filter(pl.col("flights") >= 30).sort("month")
    if act.height == 0:
        return "too few flights per month"
    hot = act.filter((pl.col("ratio") > RATIO_MIN) & (pl.col("c+0") > pl.col("c-1")))["month"].to_list()
    months = act["month"].to_list()
    if not hot:
        return f"no single month shows it (0/{len(months)})"
    if len(hot) >= 0.9 * len(months):
        return f"constant ({len(hot)}/{len(months)} months)"
    idx = [months.index(m) for m in hot]
    if idx == list(range(idx[0], idx[-1] + 1)):
        off = [m for m in months if m not in hot]
        return f"one period: months {hot[0]}-{hot[-1]} ({len(hot)}/{len(months)}); absent in {off}"
    return f"scattered ({len(hot)}/{len(months)} months: {hot})"


# ---------------------------------------------------------------------------
# HSV before / after
# ---------------------------------------------------------------------------
BA_LO, BA_HI = -8, 40
TAIL = (8, 25)  # minutes assumed untouched by snapping; anchors the station's own level


def _hist(sub: pl.DataFrame) -> np.ndarray:
    c = sub.filter(pl.col("d").is_between(BA_LO, BA_HI)).group_by("d").len()
    h = np.zeros(BA_HI - BA_LO + 1)
    h[c["d"].to_numpy() - BA_LO] = c["len"].to_numpy()
    return h


def snap_profile(df: pl.DataFrame, airport: str, carrier: str, months: list[int], label: str) -> pl.DataFrame:
    """Per-minute expected vs observed counts for one station and period.

    expected = the carrier's other stations' histogram (same months), scaled so its
    +8..+25 total equals this station's. The station's own late-side level comes
    from its tail; the peers only supply the shape of +1..+7 relative to that
    tail. (Scaling on the early side instead fails: HSV runs about 2x later than
    the network, so an early-side anchor overstates every late minute.)
    kept = observed / expected; missing = expected - observed.
    """
    sel = pl.col("month").is_in(months) & (pl.col("carrier") == carrier)
    hs = _hist(df.filter(sel & (pl.col("airport") == airport)))
    hp = _hist(df.filter(sel & (pl.col("airport") != airport)))
    t = slice(TAIL[0] - BA_LO, TAIL[1] - BA_LO + 1)
    tail_s, tail_p = hs[t].sum(), hp[t].sum()
    exp = hp * tail_s / tail_p
    m = np.arange(BA_LO, BA_HI + 1)
    # var(expected) from the station's tail count; var(observed) Poisson
    se = np.sqrt(hs + exp**2 / max(tail_s, 1))
    return pl.DataFrame({"airport": airport, "carrier": carrier, "period": label, "minute": m,
                         "observed": hs.astype(int), "expected": exp, "missing": exp - hs, "se": se,
                         "kept": hs / np.maximum(exp, 1e-9)})


def snap_bands(t: pl.DataFrame) -> dict:
    def band(a, b):
        x = t.filter(pl.col("minute").is_between(a, b))
        o, e = x["observed"].sum(), x["expected"].sum()
        tail_s = t.filter(pl.col("minute").is_between(*TAIL))["observed"].sum()
        return e - o, float(np.sqrt(o + e**2 / max(tail_s, 1))), o / e if e else np.nan
    z = t.filter(pl.col("minute") == 0).row(0, named=True)
    out = {"gain0": z["observed"] - z["expected"], "gain0_se": z["se"]}
    for a, b in ((1, 3), (4, 7), (1, 7)):
        out[f"miss_{a}_{b}"], out[f"se_{a}_{b}"], out[f"kept_{a}_{b}"] = band(a, b)
    return out


# ---------------------------------------------------------------------------
# Plots
# ---------------------------------------------------------------------------
BLUE, ORANGE, INK, INK2, GRID = "#257de0", "#f47230", "#191919", "#666666", "#e5e5e5"


def _style(ax):
    ax.grid(axis="y", color=GRID, lw=0.8)
    ax.set_axisbelow(True)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    ax.spines["left"].set_color(INK2)
    ax.spines["bottom"].set_color(INK2)
    ax.tick_params(colors=INK2)


def plot_station(row: dict, mon: pl.DataFrame, path: str) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    m = ALL_MINUTES
    c = np.array([row[f"c{k:+d}"] for k in m], dtype=float)
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4), gridspec_kw={"width_ratios": [1.2, 1]})
    colors = [ORANGE if k == 0 else BLUE for k in m]
    ax1.bar(m, c, width=0.8, color=colors, edgecolor="white", linewidth=2)
    xs = np.linspace(-8, 0, 50)
    ax1.plot(xs, row["fit_a"] + row["fit_b"] * xs + row["fit_q"] * xs**2, color=INK2, lw=2, ls="--",
             label="quadratic fit on -8..-1")
    ax1.plot([0], [row["expected"]], marker="o", ms=8, color=INK2, markeredgecolor="white")
    n0 = c[:9].sum()
    if row["base_share"] is not None and not np.isnan(row["base_share"]):
        ax1.hlines(row["base_share"] * n0, -0.45, 0.45, color=INK, lw=2, label="carrier peer baseline at 0")
    ax1.annotate(f"fit {row['expected']:.0f}, peers {row['base_share'] * n0:.0f}\nobserved {row['c+0']:.0f}",
                 xy=(0, row["c+0"]), xytext=(1.2, max(c) * 0.9), color=INK, fontsize=9,
                 arrowprops=dict(arrowstyle="-", color=INK2, lw=1))
    ax1.set_xticks(m)
    ax1.set_xlabel(f"{'departure' if row['phase'] == 'DEP' else 'arrival'} delay (min)")
    ax1.set_ylabel("flights")
    ax1.legend(frameon=False, fontsize=9, loc="upper left")
    tests = [t for t, f in (("peer", "flag"), ("fit", "flag_fit"), ("fit6", "flag_fit6")) if row[f]]
    ax1.set_title(f"{row['airport']} / {row['carrier']} {row['phase']}  [{', '.join(tests)}]  "
                  f"share0 {row['share0']:.1%} vs peers {row['base_share']:.1%}",
                  fontsize=10, color=INK, loc="left")

    mm = mon.sort("month")
    ax2.bar(mm["month"].to_numpy(), 100 * mm["excess_share"].to_numpy(), width=0.8, color=BLUE,
            edgecolor="white", linewidth=2)
    ax2.axhline(0, color=INK2, lw=1)
    ax2.set_xticks(range(1, 13))
    ax2.set_xlabel("month (2025)")
    ax2.set_ylabel("excess at 0 over fit, % of month's flights")
    ax2.set_title("by month", fontsize=10, color=INK, loc="left")
    for ax in (ax1, ax2):
        _style(ax)
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)


def plot_before_after(profiles: dict, path: str) -> None:
    """profiles[(carrier)] = (before_table, after_table)."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(len(profiles), 2, figsize=(13, 3.9 * len(profiles)), squeeze=False)
    for (ax1, ax2), (cr, (tb, ta)) in zip(axes, profiles.items()):
        tb = tb.filter(pl.col("minute") <= 15)
        ta = ta.filter(pl.col("minute") <= 15)
        m = tb["minute"].to_numpy()
        nb, na = tb["observed"].sum(), ta["observed"].sum()
        ax1.bar(m - 0.2, 100 * tb["observed"].to_numpy() / nb, width=0.4, color=ORANGE,
                label=f"Jan-Sep ({nb:,} flights in -8..+15)")
        ax1.bar(m + 0.2, 100 * ta["observed"].to_numpy() / na, width=0.4, color=BLUE,
                label=f"Oct-Dec ({na:,})")
        ax1.set_title(f"HSV / {cr} DEP: delay histogram, % of flights in -8..+15", fontsize=10,
                      color=INK, loc="left")
        ax1.set_ylabel("% of flights")
        ax1.legend(frameon=False, fontsize=9)
        sel = (m >= -2) & (m <= 15)
        for t, col, off, lab in ((tb, ORANGE, -0.2, "Jan-Sep"), (ta, BLUE, 0.2, "Oct-Dec")):
            k = t["kept"].to_numpy()[sel]
            se = (t["se"].to_numpy() / np.maximum(t["expected"].to_numpy(), 1e-9))[sel]
            ax2.bar(m[sel] + off, k, width=0.4, color=col, label=lab)
            ax2.errorbar(m[sel] + off, k, yerr=se, fmt="none", ecolor=INK2, elinewidth=1, capsize=2)
        ax2.axhline(1, color=INK2, lw=1, ls="--")
        ax2.set_ylim(0, 4)
        ax2.set_title("observed / expected per minute (peer shape, HSV +8..+25 level)",
                      fontsize=10, color=INK, loc="left")
        ax2.set_ylabel("kept fraction (1 = untouched)")
        ax2.legend(frameon=False, fontsize=9)
        for ax in (ax1, ax2):
            ax.set_xlabel("departure delay (min)")
            ax.set_xticks(m if ax is ax1 else m[sel])
            _style(ax)
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)


# ---------------------------------------------------------------------------
REFERENCE_FLAG = ["HSV"]
REFERENCE_CLEAN_AIRPORTS = ["MFE", "LNK"]
REFERENCE_CLEAN_CARRIERS = ["OH"]


def reference_check(res: pl.DataFrame, flag: str) -> list[str]:
    lines = []
    phase = res["phase"][0]
    for a in REFERENCE_FLAG:
        sub = res.filter(pl.col("airport") == a)
        if phase != "DEP":  # the HSV reference is a departure-side finding
            info = ", ".join(f"{r['carrier']} (c-1={r['c-1']}, c0={r['c+0']}, q_bb={r['q_bb']:.2g})"
                             for r in sub.iter_rows(named=True))
            lines.append(f"- info: {a} arrivals (reference is DEP-only): {info}")
            continue
        f = sub.filter(flag)
        status = "PASS" if f.height else "FAIL"
        lines.append(f"- {status}: {a} should be flagged -> flagged stations: "
                     f"{', '.join(f['carrier'].to_list()) or 'none'} (of {sub.height} tested)")
    for a in REFERENCE_CLEAN_AIRPORTS:
        sub = res.filter(pl.col("airport") == a)
        f = sub.filter(flag)
        status = "PASS" if f.height == 0 else "FAIL"
        lines.append(f"- {status}: {a} should be clean -> flagged: "
                     f"{', '.join(f['carrier'].to_list()) or 'none'} (of {sub.height} tested)")
    for cr in REFERENCE_CLEAN_CARRIERS:
        sub = res.filter((pl.col("carrier") == cr) & ~pl.col("airport").is_in(REFERENCE_FLAG))
        f = sub.filter(flag)
        status = "PASS" if f.height == 0 else "FAIL"
        lines.append(f"- {status}: carrier {cr} should be clean outside HSV -> flagged stations: "
                     f"{', '.join(f['airport'].to_list()) or 'none'} (of {sub.height} tested)")
    return lines


def md_table(df: pl.DataFrame, floats: dict[str, str]) -> str:
    cols = df.columns
    out = ["| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)]
    for r in df.iter_rows(named=True):
        cells = []
        for c in cols:
            v = r[c]
            ok = v is not None and not (isinstance(v, float) and np.isnan(v))
            cells.append(format(v, floats[c]) if c in floats and ok else str(v))
        out.append("| " + " | ".join(cells) + " |")
    return "\n".join(out)


def crosstab(res: pl.DataFrame, a: str, b: str) -> str:
    t = [[res.filter((pl.col(a) == x) & (pl.col(b) == y)).height for y in (True, False)] for x in (True, False)]
    return (f"| | {b}=yes | {b}=no |\n|---|---|---|\n| {a}=yes | {t[0][0]} | {t[0][1]} |\n"
            f"| {a}=no | {t[1][0]} | {t[1][1]} |")


FMT = {"share0": ".2%", "base_share": ".2%", "share_ratio": ".2f", "rho": ".4f", "q_bb": ".1e",
       "excess_bb": ".0f", "expected": ".0f", "ratio": ".2f", "z": ".1f", "q": ".1e", "excess": ".0f",
       "excess_share": ".2%", "expected6": ".0f", "ratio6": ".2f", "z6": ".1f", "q6": ".1e", "fit_sd": ".0f"}
SHOW = ["airport", "carrier", "flights", "c-2", "c-1", "c+0", "c+1", "share0", "base_share", "rho", "q_bb",
        "expected", "z", "q", "flag", "flag_fit"]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="usaBTSdata")
    ap.add_argument("--out", default="research/swap_scan/out/bts")
    a = ap.parse_args()
    paths = sorted(glob.glob(os.path.join(a.data, "*.csv")))
    if not paths:
        sys.exit(f"no CSVs in {a.data}")
    os.makedirs(os.path.join(a.out, "plots"), exist_ok=True)

    all_res, all_flag, all_mon = [], [], []
    report = [
        "# BTS zero-spike station scan", "",
        f"Files: {len(paths)} monthly CSVs from `{a.data}`. Station = (airport, carrier) with "
        f">= {MIN_FLIGHTS} flights; delays are the signed `DepDelay` / `ArrDelay` in whole minutes.", "",
        "## Tests", "",
        f"- **Main (peer baseline).** share0 = c[0] / sum(c[-8..0]), compared with the same carrier's "
        f"pooled share at its other stations (leave-station-out). Overdispersion between stations is "
        f"fit by moments on those peers, and the test is a one-sided beta-binomial upper tail. It needs "
        f">= {MIN_PEERS} peer stations. Flag = BH q < {Q_LEVEL} and c[0] > c[-1].",
        f"- **Cross-check (fit).** Quadratic on -8..-1 extrapolated to 0, with Var = expected + "
        f"sigma^2 * h0 (h0 = {leverage_at_0(-8):.2f}). Flag = BH q < {Q_LEVEL}, c[0] > c[-1] and "
        f"ratio > {RATIO_MIN}.",
        f"- **Sensitivity (fit6).** The same with the quadratic on -6..-1 (h0 = {leverage_at_0(-6):.2f}).",
        "- **Literal spec.** Poisson p on the -8..-1 fit, kept as `flag_spec` in `candidates.csv` only.", "",
    ]
    df_dep = None
    for phase in ("DEP", "ARR"):
        df = load(paths, phase)
        if phase == "DEP":
            df_dep = df
        res = scan(df, phase)
        any_flag = res.filter(pl.col("flag") | pl.col("flag_fit") | pl.col("flag_fit6"))
        mon = by_month(df, any_flag, phase)
        patterns = {}
        for row in any_flag.iter_rows(named=True):
            key = (row["airport"], row["carrier"])
            mrow = mon.filter((pl.col("airport") == key[0]) & (pl.col("carrier") == key[1]))
            patterns[key] = temporal_pattern(mrow)
            plot_station(row, mrow, os.path.join(a.out, "plots", f"{phase}_{key[0]}_{key[1]}.png"))
        any_flag = any_flag.with_columns(pl.Series(
            "pattern", [patterns[(r["airport"], r["carrier"])] for r in any_flag.iter_rows(named=True)],
            dtype=pl.Utf8))
        all_res.append(res)
        all_flag.append(any_flag)
        if mon.height:
            all_mon.append(mon)

        flagged = any_flag.filter("flag")
        n_untested = res.filter(pl.col("p_bb").is_null() | pl.col("p_bb").is_nan()).height
        report += [
            f"## {phase}", "",
            f"{df.height:,} flights with a signed delay; {res.height} stations; {n_untested} have too few "
            f"same-carrier peers for the main test. Flagged: **main {res['flag'].sum()}**, fit "
            f"{res['flag_fit'].sum()}, fit6 {res['flag_fit6'].sum()} (literal Poisson spec: "
            f"{res['flag_spec'].sum()}).", "",
            "### Reference check (main flag)", *reference_check(res, "flag"), "",
            "### Reference check (fit cross-check)", *reference_check(res, "flag_fit"), "",
        ]
        if flagged.height:
            report += ["### Main-flagged stations (sorted by excess over the peer baseline)", "",
                       md_table(flagged.select("airport", "carrier", "flights", "c-1", "c+0", "share0",
                                               "base_share", "share_ratio", "excess_bb", "q_bb", "flag_fit",
                                               "flag_fit6", "pattern"), FMT), ""]
        report += ["### Agreement: main vs fit", "", crosstab(res, "flag", "flag_fit"), ""]
        dis = res.filter(pl.col("flag") != pl.col("flag_fit"))
        if dis.height:
            report += ["Disagreements:", "", md_table(dis.select(SHOW), FMT), ""]
        report += ["### Sensitivity: fit window -8..-1 vs -6..-1", "", crosstab(res, "flag_fit", "flag_fit6"), ""]
        dis6 = res.filter(pl.col("flag_fit") != pl.col("flag_fit6"))
        if dis6.height:
            report += ["Disagreements:", "",
                       md_table(dis6.select("airport", "carrier", "flights", "c-6", "c-5", "c-4", "c-3", "c-2",
                                            "c-1", "c+0", "expected", "z", "q", "expected6", "z6", "q6",
                                            "flag", "flag_fit", "flag_fit6"), FMT), ""]
        if any_flag.height:
            report += ["### Plots (stations flagged by any test)", ""] + [
                f"![{phase} {r['airport']} {r['carrier']}](plots/{phase}_{r['airport']}_{r['carrier']}.png)"
                for r in any_flag.iter_rows(named=True)] + [""]
        near = res.filter(~pl.col("flag") & pl.col("sticks_out") & pl.col("q_bb").is_not_null()) \
            .sort("q_bb").head(10)
        if near.height:
            report += ["### Near misses on the main test (c[0] > c[-1], lowest q_bb first)", "",
                       md_table(near.select(SHOW), FMT), ""]

    # HSV before / after (departures)
    profiles, rows, tables = {}, [], []
    for cr in ("OH", "MQ"):
        tb = snap_profile(df_dep, "HSV", cr, list(range(1, 10)), "Jan-Sep")
        ta = snap_profile(df_dep, "HSV", cr, [10, 11, 12], "Oct-Dec")
        profiles[cr] = (tb, ta)
        tables += [tb, ta]
        for t in (tb, ta):
            s = snap_bands(t)
            rows.append(f"| HSV/{cr} | {t['period'][0]} | {s['gain0']:.0f} +- {s['gain0_se']:.0f} | "
                        f"{s['kept_1_3']:.2f} | {s['miss_1_3']:.0f} +- {s['se_1_3']:.0f} | {s['kept_4_7']:.2f} | "
                        f"{s['miss_4_7']:.0f} +- {s['se_4_7']:.0f} | {s['miss_1_7']:.0f} +- {s['se_1_7']:.0f} |")
    ba = pl.concat(tables)
    ba.write_csv(os.path.join(a.out, "hsv_before_after.csv"))
    plot_before_after(profiles, os.path.join(a.out, "plots", "HSV_before_after.png"))
    wide = (ba.filter(pl.col("minute").is_between(-2, 8))
            .select("carrier", "period", "minute", "observed", "expected", "kept"))
    report += [
        "## HSV before/after (departures, Jan-Sep 2025 vs Oct-Dec 2025)", "",
        f"Expected counts per minute use the carrier's other stations in the same months for the "
        f"shape, scaled to HSV's own +{TAIL[0]}..+{TAIL[1]} min count. Those minutes are assumed "
        f"untouched by snapping, and HSV runs about 2x later than the network, so an early-side anchor "
        f"would overstate every late minute. kept = observed / expected; missing = expected - observed. "
        f"If flights were moved from +1..+K to 0, the gain at 0 should equal the missing count over "
        f"+1..+K.", "",
        "| station | period | gain at 0 | kept +1..+3 | missing +1..+3 | kept +4..+7 | missing +4..+7 | "
        "missing +1..+7 |",
        "|---|---|---|---|---|---|---|---|", *rows, "",
        "Per minute (-2..+8):", "",
        md_table(wide, {"expected": ".1f", "kept": ".2f"}), "",
        "![HSV before/after](plots/HSV_before_after.png)", "",
    ]

    pl.concat(all_res).write_csv(os.path.join(a.out, "candidates.csv"))
    pl.concat(all_flag).write_csv(os.path.join(a.out, "flagged.csv"))
    if all_mon:
        pl.concat(all_mon).sort("phase", "airport", "carrier", "month").write_csv(
            os.path.join(a.out, "flagged_by_month.csv"))
    with open(os.path.join(a.out, "REPORT.md"), "w", encoding="utf-8") as fh:
        fh.write("\n".join(report) + "\n")
    print("\n".join(report))


if __name__ == "__main__":
    main()
