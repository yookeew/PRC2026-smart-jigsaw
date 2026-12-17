"""Task 2: PRC swap scanner. Find substituted timestamps without being told where.

label = BLOCK_TIME_UTC_mvt (off-block for DEP, in-block for ARR). Every other
timestamp column is a reference. For each (airport, phase, year) group and each
reference, D = label - ref in seconds is scanned for
  Test A (copies): a spike at one exact offset (label copied from ref + v),
  Test B (shifts): the main hump repeated at +-1 h, +-2 h, +-24 h (time zone / day slips).
DEP labels are blank in the 2026 files, so DEP is 2025 only; ARR is 2025 and 2026.

Read-only on data/; writes only to research/swap_scan/out/prc/.

Usage:
    python research/swap_scan/prc_scan.py [--raw data/raw] [--ranking data/ranking/final_ranking.parquet]
"""
from __future__ import annotations

import argparse
import glob
import os
import sys

os.environ.setdefault("POLARS_UNKNOWN_EXTENSION_TYPE_BEHAVIOR", "load_as_storage")

import numpy as np  # noqa: E402
import polars as pl  # noqa: E402

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from swapstats import RING, bh_qvalues, copy_test, hump, shift_test  # noqa: E402

LABEL = "BLOCK_TIME_UTC_mvt"
TS_COLS = ["MVT_TIME_UTC_mvt", "BLOCK_TIME_UTC_mvt", "SCHED_TIME_UTC_mvt", "LOBT_flt", "IOBT_flt",
           "EOBT_1_flt", "ARVT_1_flt", "AOBT_3_flt", "ARVT_3_flt"]
REFS = [c for c in TS_COLS if c != LABEL]
SHORT = {c: c.replace("_UTC_mvt", "").replace("_TIME", "").replace("_flt", "") for c in TS_COLS}

# References describing the same airport as the label. The others sit at the far end
# of the flight, so D = label - ref is a flight duration: its distribution has route-
# length modes about an hour apart, which the shift test cannot tell from a shift.
SAME_AIRPORT = {
    "DEP": {"MVT_TIME_UTC_mvt", "SCHED_TIME_UTC_mvt", "LOBT_flt", "IOBT_flt", "EOBT_1_flt", "AOBT_3_flt"},
    "ARR": {"MVT_TIME_UTC_mvt", "SCHED_TIME_UTC_mvt", "ARVT_1_flt", "ARVT_3_flt"},
}

Q_LEVEL = 0.01
SHARP_MIN = 5.0
CORR_MIN = 0.7
MIN_EXCESS = 10      # a copy must explain at least this many rows
MIN_GROUP = 1000     # rows with label and ref both present


# ---------------------------------------------------------------------------
# Data
# ---------------------------------------------------------------------------

def load(raw_dir: str, ranking: str | None) -> pl.DataFrame:
    """All movements with timestamps as int64 epoch seconds, plus apt/phase/year."""
    cols = ["PHASE_mvt", "ADEP_mvt", "ADES_mvt"] + TS_COLS
    frames = [pl.scan_parquet(sorted(glob.glob(os.path.join(raw_dir, "*.parquet")))).select(cols)]
    if ranking and os.path.exists(ranking):
        frames.append(pl.scan_parquet(ranking).select(cols))
    df = pl.concat(frames).with_columns(
        pl.when(pl.col("PHASE_mvt") == "DEP").then(pl.col("ADEP_mvt")).otherwise(pl.col("ADES_mvt")).alias("apt"),
        pl.col("PHASE_mvt").alias("phase"),
        pl.col("MVT_TIME_UTC_mvt").dt.year().alias("year"),
        *[pl.col(c).dt.epoch("s").alias(c) for c in TS_COLS],
    ).select(["apt", "phase", "year"] + TS_COLS).collect()
    return df


def context(sub: pl.DataFrame, ref: str) -> np.ndarray:
    """Where the reference sits relative to the actual movement, in minutes.

    ref - MVT for every reference except MVT itself, which uses SCHED - MVT.
    """
    other = "SCHED_TIME_UTC_mvt" if ref == "MVT_TIME_UTC_mvt" else ref
    return ((sub[other] - sub["MVT_TIME_UTC_mvt"]) / 60.0).to_numpy()


# ---------------------------------------------------------------------------
# Scan
# ---------------------------------------------------------------------------

def scan_frame(df: pl.DataFrame, refs: list[str] = REFS, label: str = LABEL, top_k: int = 50) -> pl.DataFrame:
    """All copy and shift candidates for every (apt, phase, year, ref)."""
    rows = []
    for (apt, phase, year), g in df.group_by(["apt", "phase", "year"], maintain_order=True):
        n_group = g.height
        for ref in refs:
            sub = g.filter(pl.col(label).is_not_null() & pl.col(ref).is_not_null())
            if sub.height < MIN_GROUP:
                continue
            D = (sub[label] - sub[ref]).to_numpy()
            key = {"apt": apt, "phase": phase, "year": year, "ref": SHORT[ref], "ref_col": ref,
                   "ref_kind": "same" if ref in SAME_AIRPORT.get(phase, set()) else "cross",
                   "n_group": n_group, "n_pairs": sub.height}
            for r in copy_test(D, top_k):
                rows.append({**key, "test": "copy", **r})
            for r in shift_test(D):
                rows.append({**key, "test": "shift", **r})
    res = pl.DataFrame(rows, infer_schema_length=None)
    res = res.with_columns(pl.Series("q", bh_qvalues(res["p"].to_numpy())))
    res = res.with_columns(
        pl.when(pl.col("test") == "copy")
        .then((pl.col("q") < Q_LEVEL) & (pl.col("sharp") > SHARP_MIN) & (pl.col("excess") >= MIN_EXCESS))
        .otherwise((pl.col("q") < Q_LEVEL) & (pl.col("corr") > CORR_MIN))
        .alias("flag_raw"),
        # what the literal spec would have flagged for copies (no seconds-profile correction)
        pl.when(pl.col("test") == "copy")
        .then((pl.col("q") < Q_LEVEL) & (pl.col("sharp_spec") > SHARP_MIN))
        .otherwise(None).alias("flag_spec_copy"),
    )
    # final flag: shifts must show against a same-airport reference (a real label shift
    # shows against every reference; a route-length mode only against cross-airport ones)
    res = res.with_columns(
        (pl.col("flag_raw") & ((pl.col("test") == "copy") | (pl.col("ref_kind") == "same"))).alias("flag"))
    return res


def candidate_mask(D: np.ndarray, row: dict) -> np.ndarray:
    """Rows that make up a flagged candidate."""
    v = row["offset_s"]
    if row["test"] == "copy":
        return np.abs(D - v) <= 6
    # shift: rows inside the shifted window (includes background rows; see bg_frac)
    W = row["W_bins"]
    b = np.floor_divide(D, 60)
    c = row["peak_offset_s"] // 60 + v // 60
    return (b >= c - W) & (b <= c + W)


def describe(df: pl.DataFrame, flagged: pl.DataFrame) -> tuple[pl.DataFrame, pl.DataFrame]:
    """For each flagged candidate: range of the reference's values (relative to
    the movement) inside vs outside the candidate, and the candidate's rate per
    decile of that context. The swap probability may depend on the true value
    (HSV snaps only small delays), so a narrow inside range is informative."""
    summ, dec = [], []
    for row in flagged.iter_rows(named=True):
        g = df.filter((pl.col("apt") == row["apt"]) & (pl.col("phase") == row["phase"]) &
                      (pl.col("year") == row["year"]) & pl.col(LABEL).is_not_null() &
                      pl.col(row["ref_col"]).is_not_null())
        D = (g[LABEL] - g[row["ref_col"]]).to_numpy()
        m = candidate_mask(D, row)
        ctx = context(g, row["ref_col"])
        delay = ((g["MVT_TIME_UTC_mvt"] - g["SCHED_TIME_UTC_mvt"]) / 60.0).to_numpy()
        ok = ~np.isnan(ctx)
        q = lambda x: np.nanpercentile(x, [5, 50, 95]) if x.size else [np.nan] * 3  # noqa: E731
        ci, co, di = q(ctx[m & ok]), q(ctx[~m & ok]), q(delay[m])
        same_as = []
        for oc in REFS:
            if oc == row["ref_col"] or oc not in g.columns:
                continue
            eq = (g[oc] == g[row["ref_col"]]).fill_null(False).to_numpy()[m]
            if m.sum() and eq.mean() >= 0.9:
                same_as.append(SHORT[oc])
        summ.append({"cid": row["cid"], "same_as": ",".join(same_as), "ctx_in_p5": ci[0], "ctx_in_p50": ci[1], "ctx_in_p95": ci[2],
                     "ctx_out_p5": co[0], "ctx_out_p50": co[1], "ctx_out_p95": co[2],
                     "delay_in_p5": di[0], "delay_in_p50": di[1], "delay_in_p95": di[2],
                     "rows_in": int(m.sum())})
        edges = np.unique(np.nanpercentile(ctx[ok], np.linspace(0, 100, 11)))
        k = np.clip(np.searchsorted(edges, ctx[ok], "right") - 1, 0, len(edges) - 2)
        for d in range(len(edges) - 1):
            sel = k == d
            dec.append({"cid": row["cid"], "decile": d + 1, "ctx_lo": edges[d], "ctx_hi": edges[d + 1],
                        "rows": int(sel.sum()), "rate": float(m[ok][sel].mean()) if sel.any() else np.nan})
    return pl.DataFrame(summ), pl.DataFrame(dec)


# ---------------------------------------------------------------------------
# Plots
# ---------------------------------------------------------------------------
BLUE, ORANGE, INK, INK2, GRID = "#257de0", "#f47230", "#191919", "#666666", "#e5e5e5"


def _style(ax):
    ax.grid(axis="y", color=GRID, lw=0.8)
    ax.set_axisbelow(True)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(INK2)
    ax.tick_params(colors=INK2)


def plot_candidate(df: pl.DataFrame, row: dict, dec: pl.DataFrame, path: str) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    g = df.filter((pl.col("apt") == row["apt"]) & (pl.col("phase") == row["phase"]) &
                  (pl.col("year") == row["year"]) & pl.col(LABEL).is_not_null() &
                  pl.col(row["ref_col"]).is_not_null())
    D = (g[LABEL] - g[row["ref_col"]]).to_numpy()
    v = row["offset_s"]
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 4), gridspec_kw={"width_ratios": [1.4, 1]})
    if row["test"] == "copy":
        size = f"{row['share6_raw']:.1%} of rows ({row['share6']:.1%} above background)"
    else:
        size = f"{row['excess']:.0f} rows above background ({row['share']:.2%})"
    title = (f"{row['apt']} {row['phase']} {row['year']}: {SHORT[LABEL]} - {row['ref']}, "
             f"{row['test']} at {v:+d} s, {size}")
    if row["test"] == "copy":
        lo, hi = v - 150, v + 150
        x = np.arange(lo, hi + 1)
        c = np.bincount(D[(D >= lo) & (D <= hi)] - lo, minlength=x.size)
        ax1.bar(x, c, width=1.0, color=[ORANGE if abs(t - v) <= 6 else BLUE for t in x])
        ax1.axvspan(v - RING[1], v - RING[0], color=GRID, alpha=0.5, lw=0)
        ax1.axvspan(v + RING[0], v + RING[1], color=GRID, alpha=0.5, lw=0, label="background ring")
        ax1.set_xlabel("D = label - ref (s)")
        ax1.set_ylabel("rows per second")
        ax1.set_yscale("symlog", linthresh=10)
        ax1.legend(frameon=False, fontsize=9)
    else:
        hist, origin, pk, W = hump(D)
        k = v // 60
        lo_i, hi_i = min(pk, pk + k) - W - 45, max(pk, pk + k) + W + 45
        lo_i, hi_i = max(lo_i, 0), min(hi_i, hist.size - 1)
        xb = (origin + np.arange(lo_i, hi_i + 1)) * 60 / 3600.0
        ax1.bar(xb, hist[lo_i:hi_i + 1] + 0.5, width=1 / 60, color=BLUE)
        for c0, col in ((pk, INK2), (pk + k, ORANGE)):
            ax1.axvspan((origin + c0 - W) / 60, (origin + c0 + W + 1) / 60, color=col, alpha=0.15, lw=0)
        ax1.set_yscale("log")
        ax1.set_xlabel("D = label - ref (h), 60 s bins; grey = main hump, orange = shifted window")
        ax1.set_ylabel("rows per minute")
    ax1.set_title(title, fontsize=10, color=INK, loc="left")
    d = dec.filter(pl.col("cid") == row["cid"]).sort("decile")
    if d.height:
        labels = [f"{a:.0f}..{b:.0f}" for a, b in zip(d["ctx_lo"], d["ctx_hi"])]
        ax2.bar(np.arange(d.height), 100 * d["rate"].to_numpy(), color=BLUE, width=0.8,
                edgecolor="white", linewidth=2)
        ax2.set_xticks(np.arange(d.height))
        ax2.set_xticklabels(labels, rotation=45, ha="right", fontsize=8)
        other = "SCHED" if row["ref"] == "MVT" else row["ref"]
        ax2.set_xlabel(f"decile of {other} - MVT (min)")
        ax2.set_ylabel("% of rows in the candidate")
        ax2.set_title("rate by where the reference sits", fontsize=10, color=INK, loc="left")
    for ax in (ax1, ax2):
        _style(ax)
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)


# ---------------------------------------------------------------------------
# Report
# ---------------------------------------------------------------------------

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


def resolution_table(df: pl.DataFrame) -> pl.DataFrame:
    """Share of each column's values on whole minutes, and within +-5 s of one."""
    out = []
    for (apt, phase), g in df.filter(pl.col("year") == 2025).group_by(["apt", "phase"], maintain_order=True):
        r = {"apt": apt, "phase": phase}
        for c in TS_COLS:
            s = g[c].drop_nulls() % 60
            r[SHORT[c]] = f"{(s == 0).mean():.2f}/{((s <= 5) | (s >= 55)).mean():.2f}" if s.len() else "-"
        out.append(r)
    return pl.DataFrame(out).sort("apt", "phase")


def lirf_check(res: pl.DataFrame) -> tuple[bool, str]:
    hit = res.filter((pl.col("apt") == "LIRF") & (pl.col("phase") == "DEP") & (pl.col("year") == 2025) &
                     (pl.col("ref") == "SCHED") & (pl.col("test") == "copy") & (pl.col("offset_s").abs() <= 6))
    if hit.height == 0:
        return False, "no LIRF DEP SCHED copy candidate near offset 0 at all"
    h = hit.sort("share6", descending=True).row(0, named=True)
    ok = bool(h["flag"]) and 0.15 <= h["share6_raw"] <= 0.21
    return ok, (f"found without being told: LIRF DEP 2025, ref SCHED, copy at offset {h['offset_s']:+d} s, "
                f"flagged={h['flag']} (sharp {h['sharp']:.1f}, q {h['q']:.1e}). Rows inside the copy "
                f"(|D - v| <= 6 s): **{h['share6_raw']:.1%}** of {h['n']:,} departures, against the ~18% "
                f"reference (`reports/lirf_investigation.md`: |BLOCK - SCHED| < 30 s = 18.1%). "
                f"After subtracting the background estimated from the neighbouring minute-teeth (flights "
                f"that genuinely pushed back in their scheduled minute), the excess is {h['share6']:.1%}.")


FMT = {"share": ".2%", "share6": ".2%", "sharp": ".1f", "sharp_spec": ".1f", "expected": ".1f", "q": ".1e",
       "excess": ".0f", "excess6": ".0f", "corr": ".2f", "z": ".1f", "background": ".0f", "window": ".0f",
       "ctx_in_p5": ".0f", "ctx_in_p50": ".0f", "ctx_in_p95": ".0f", "ctx_out_p5": ".0f",
       "ctx_out_p50": ".0f", "ctx_out_p95": ".0f", "delay_in_p50": ".0f", "bg_frac": ".0%", "share_se": ".2%", "share6_raw": ".2%"}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw", default="data/raw")
    ap.add_argument("--ranking", default="data/ranking/final_ranking.parquet")
    ap.add_argument("--out", default="research/swap_scan/out/prc")
    a = ap.parse_args()
    os.makedirs(os.path.join(a.out, "plots"), exist_ok=True)

    df = load(a.raw, a.ranking)
    res = scan_frame(df)
    res = res.with_columns(pl.int_range(pl.len()).alias("cid"))
    res.write_csv(os.path.join(a.out, "candidates.csv"))
    flagged = res.filter("flag")
    summ, dec = describe(df, flagged)
    if flagged.height:
        flagged = flagged.join(summ, on="cid", how="left")
        flagged = flagged.with_columns(
            pl.when(pl.col("test") == "shift").then(pl.col("background") / pl.col("window"))
            .otherwise(pl.col("expected") / (pl.col("excess") + pl.col("expected"))).alias("bg_frac"))
    flagged.write_csv(os.path.join(a.out, "flagged.csv"))
    dec.write_csv(os.path.join(a.out, "flagged_context_deciles.csv"))
    for row in flagged.iter_rows(named=True):
        plot_candidate(df, row, dec, os.path.join(
            a.out, "plots", f"{row['apt']}_{row['phase']}_{row['year']}_{row['ref']}_{row['test']}_{row['offset_s']:+d}.png"))

    ok, msg = lirf_check(res)
    groups = df.group_by("apt", "phase", "year").agg(pl.len().alias("rows"),
                                                     pl.col(LABEL).is_not_null().sum().alias("with_label"))
    copies = flagged.filter(pl.col("test") == "copy").sort("share6", descending=True)
    shifts = flagged.filter(pl.col("test") == "shift").sort("share", descending=True)
    spec_only = res.filter((pl.col("test") == "copy") & pl.col("flag_spec_copy") & ~pl.col("flag"))
    cross = res.filter((pl.col("test") == "shift") & pl.col("flag_raw") & ~pl.col("flag")) \
        .sort("share", descending=True)
    findings_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "prc_findings.md")
    findings = open(findings_path, encoding="utf-8").read().strip().splitlines() if os.path.exists(findings_path) else []
    report = [
        "# PRC swap scan", "",
        "## Method", "",
        f"label = `{LABEL}`. References = every other timestamp column: "
        f"{', '.join('`' + c + '`' for c in REFS)}. For each (airport, phase, year) group and reference, "
        f"D = label - ref in whole seconds, over rows where both are present (>= {MIN_GROUP}). DEP labels "
        f"are blank in 2026, so DEP is 2025 only; ARR covers 2025 and 2026 (`{a.ranking}`).", "",
        f"- **Test A (copies).** The 50 most frequent D values, at least 10 s apart. near = rows with "
        f"|D - v| <= 3 s; local = mean rows per second over 10..120 s either side. Expected near = the "
        f"ring count redistributed by D's seconds-within-minute profile, which is estimated with "
        f"v +- 120 s left out. sharp = near / expected; Poisson p. With uniform seconds this is exactly "
        f"the spec's near / (7 local); the spec's version is kept as `sharp_spec`. Flag = BH q < "
        f"{Q_LEVEL}, sharp > {SHARP_MIN:g} and excess >= {MIN_EXCESS} rows. share6 = the same excess "
        f"over +-6 s, which captures copies smeared by the +-5 s jitter some airports carry.",
        f"- **Test B (shifts).** 60 s bins. Main hump = the peak of a 5-bin median-filtered histogram, "
        f"so a one-bin copy spike cannot pose as the hump; W = 2 x its half-width at half maximum, "
        f"clipped to 3..20 bins. For s in +-3600, +-7200, +-86400, the region peak + s +- (W + 23) "
        f"is fit by weighted least squares as a quadratic background plus w x (the main hump over "
        f"+-W, moved by s). w estimates the shifted share. Its SE is inflated for misfit, and z = w / SE. "
        f"corr = correlation of (window - fitted background) with the main hump over +-W. A plain "
        f"flank-interpolated background failed on skewed delay humps (the main tail under the window), "
        f"and a full-width template leaked the main tail into w; this form is biased low, not high. "
        f"Flag = BH q < {Q_LEVEL} and corr > {CORR_MIN:g}.",
        f"- BH over all {res.height:,} candidates together.", "",
        "- **Context.** For each flagged candidate, the reference's position relative to the actual "
        "movement (ref - MVT, or SCHED - MVT when ref is MVT) inside vs outside the candidate, and the "
        "candidate's rate per decile of that context. This is the PRC analogue of HSV snapping only "
        "small delays.", "",
        "## Timestamp columns and resolution", "",
        "Cell = share of values on :00 / share within +-5 s of a whole minute (2025). Uniform seconds "
        "give 0.02 / 0.18; a whole-minute column gives 1.00 / 1.00; minute + +-5 s jitter gives "
        "about 0.08 / 1.00.", "",
        md_table(resolution_table(df), {}), "",
        "## LIRF acceptance check", "",
        f"**{'PASS' if ok else 'FAIL'}**: {msg}", "",
        *findings, "",
        "## Flagged copies", "",
        f"{copies.height} flagged. ctx = ref - MVT in minutes (SCHED - MVT for ref = MVT): p5 / p50 / "
        f"p95 for rows in the candidate vs all other rows. delay_in_p50 = median MVT - SCHED of the "
        f"candidate rows.", "",
        md_table(copies.select("apt", "phase", "year", "ref", "same_as", "offset_s", "n", "sharp",
                               "share6_raw", "share6", "q", "ctx_in_p5", "ctx_in_p50", "ctx_in_p95", "ctx_out_p5",
                               "ctx_out_p50", "ctx_out_p95", "delay_in_p50"), FMT) if copies.height else "", "",
        "## Flagged shifts", "",
        f"{shifts.height} flagged. bg_frac = background share of the rows in the shifted window, so the "
        f"context ranges for shifts are diluted by that much.", "",
        md_table(shifts.select("apt", "phase", "year", "ref", "offset_s", "W_bins", "n", "window", "background",
                               "share", "share_se", "corr", "z", "q", "bg_frac", "ctx_in_p50", "ctx_out_p50"), FMT)
        if shifts.height else "", "",
        "## Shifts rejected: cross-airport references only", "",
        f"{cross.height} shift candidates pass q and corr but only against references at the far end of "
        f"the flight (ARVT_* for departures; LOBT/IOBT/EOBT_1/AOBT_3 for arrivals). There D is a flight "
        f"duration, and route lengths cluster about an hour apart. A real label shift would also show "
        f"against the same-airport references, and it does not.", "",
        md_table(cross.select("apt", "phase", "year", "ref", "offset_s", "share", "corr", "z", "q"), FMT)
        if cross.height else "", "",
        "## Per airport and column (final flags)", "",
    ]
    if flagged.height:
        share_pct = (100 * pl.when(pl.col("test") == "copy").then(pl.col("share6"))
                     .otherwise(pl.col("share"))).round(1)
        piv = (flagged.with_columns(
            pl.concat_str([pl.col("test"), pl.lit(" "),
                           pl.when(pl.col("offset_s") >= 0).then(pl.lit("+")).otherwise(pl.lit("")),
                           pl.col("offset_s").cast(pl.Utf8), pl.lit("s "),
                           share_pct.cast(pl.Utf8), pl.lit("%")]).alias("cell"))
               .group_by("apt", "phase", "year", "ref").agg(pl.col("cell").str.join("; "))
               .pivot(on="ref", index=["apt", "phase", "year"], values="cell").sort("apt", "phase", "year"))
        report += ["Each cell lists flagged items as test, offset, share.", "", md_table(piv.fill_null(""), {}), ""]
    report += [
        "## False-alarm patterns", "",
        f"- Copies the spec's sharp (near / 7 local) would flag but the seconds-profile test does not: "
        f"{spec_only.height}. These are teeth of the 60 s comb that whole-minute or +-5 s-jittered "
        f"timestamps put on D, not copies.", "",
        "## Plots", "",
        *[f"![{r['apt']} {r['phase']} {r['year']} {r['ref']} {r['test']} {r['offset_s']:+d}]"
          f"(plots/{r['apt']}_{r['phase']}_{r['year']}_{r['ref']}_{r['test']}_{r['offset_s']:+d}.png)"
          for r in flagged.iter_rows(named=True)], "",
        "## Groups", "", md_table(groups.sort("apt", "phase", "year"), {}), "",
    ]
    with open(os.path.join(a.out, "REPORT.md"), "w", encoding="utf-8") as fh:
        fh.write("\n".join(report) + "\n")
    print("\n".join(report))


if __name__ == "__main__":
    main()
