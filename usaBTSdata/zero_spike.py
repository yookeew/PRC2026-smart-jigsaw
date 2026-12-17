"""Check BTS on-time data for a 'copied schedule' spike at exactly 0 departure delay.

Usage:
    python bts_zero_spike.py path/to/file.csv [more.csv ...]

Compares the number of flights with delay == 0 against a straight-line trend
through the early minutes (-4..-1), extended to 0. The delay distribution has a
cliff just after 0, so averaging both sides would overstate the spike. A real
copy-the-schedule effect shows up as a ratio well above 1, often concentrated
in a few airports or airlines.
"""
import os
import sys
import math
import pandas as pd

LEFT = [-4, -3, -2, -1]  # baseline: straight line through these minutes, extended to 0
MIN_FLIGHTS = 2000  # skip small groups in the breakdowns


def find_col(cols, *names):
    lower = {c.lower(): c for c in cols}
    for n in names:
        if n.lower() in lower:
            return lower[n.lower()]
    return None


def load(paths):
    frames = []
    for p in paths:
        head = pd.read_csv(p, nrows=0)
        delay = find_col(head.columns, "DEP_DELAY", "DepDelay", "dep_delay")
        if delay is None:
            sys.exit(f"{p}: no signed departure delay column (DEP_DELAY / DepDelay). "
                     f"Do not use DEP_DELAY_NEW or DepDelayMinutes: they set early flights to 0.")
        airline = find_col(head.columns, "OP_UNIQUE_CARRIER", "Reporting_Airline",
                           "OP_CARRIER", "IATA_CODE_Reporting_Airline", "airline", "carrier")
        origin = find_col(head.columns, "ORIGIN", "Origin", "origin")
        sched = find_col(head.columns, "CRS_DEP_TIME", "CRSDepTime", "crs_dep_time")
        actual = find_col(head.columns, "DEP_TIME", "DepTime", "dep_time")
        use = [c for c in (delay, airline, origin, sched, actual) if c]
        df = pd.read_csv(p, usecols=use, low_memory=False)
        df = df.rename(columns={delay: "delay", airline: "airline", origin: "origin",
                                sched: "sched", actual: "actual"})
        df["file"] = os.path.splitext(os.path.basename(p))[0]
        frames.append(df)
    df = pd.concat(frames, ignore_index=True)
    df = df.dropna(subset=["delay"])
    df["delay"] = df["delay"].round().astype(int)
    if (df["delay"] < 0).sum() == 0:
        sys.exit("No negative delays found: this column looks clipped (early flights set to 0). "
                 "Use the signed DEP_DELAY column instead.")
    return df


def spike(delays):
    """Count at 0 against the early-side trend extended to 0."""
    counts = delays.value_counts()
    at0 = int(counts.get(0, 0))
    ys = [int(counts.get(k, 0)) for k in LEFT]
    n = len(LEFT)
    mx, my = sum(LEFT) / n, sum(ys) / n
    sxx = sum((x - mx) ** 2 for x in LEFT)
    slope = sum((x - mx) * (y - my) for x, y in zip(LEFT, ys)) / sxx
    expected = max(my + slope * (0 - mx), 1.0)
    ratio = at0 / expected
    z = (at0 - expected) / math.sqrt(expected)
    excess = (at0 - expected) / len(delays) * 100 if len(delays) else float("nan")
    return at0, expected, ratio, z, excess


def bars(delays, label):
    vc = delays.value_counts()
    top = max([vc.get(k, 0) for k in range(-5, 6)] + [1])
    print(f"\n  {label}")
    for m in range(-5, 6):
        print(f"    {m:+3d} min  {vc.get(m, 0):>9,}  {'#' * int(50 * vc.get(m, 0) / top)}")


def table(df, by):
    rows = []
    for key, g in df.groupby(by):
        if len(g) < MIN_FLIGHTS:
            continue
        at0, neigh, ratio, z, excess = spike(g["delay"])
        rows.append({by: key, "flights": len(g), "at_0": at0, "expected": round(neigh, 1),
                     "ratio": round(ratio, 2), "z": round(z, 1), "excess_%": round(excess, 2)})
    return pd.DataFrame(rows).sort_values("ratio", ascending=False)


def main():
    if len(sys.argv) < 2:
        sys.exit(__doc__)
    df = load(sys.argv[1:])
    print(f"{len(df):,} flights with a departure delay\n")

    print("Counts by delay minute (-5..+5):")
    bars(df["delay"], "all flights")

    at0, neigh, ratio, z, excess = spike(df["delay"])
    print(f"\nOverall: {at0:,} at 0 vs {neigh:,.0f} expected from the early-side trend -> ratio {ratio:.2f}, "
          f"z {z:.1f}, excess {excess:.2f}% of flights")

    if {"sched", "actual"} <= set(df.columns):
        same = (df["sched"] == df["actual"]).mean() * 100
        print(f"Actual time identical to scheduled time: {same:.2f}% of flights")

    pd.set_option("display.width", 140)
    if df["file"].nunique() > 1:
        print("\nBy file (month), in file order:")
        rows = []
        for f, g in df.groupby("file", sort=True):
            at0, neigh, ratio, z, excess = spike(g["delay"])
            rows.append({"file": f, "flights": len(g), "at_0": at0,
                         "expected": round(neigh, 1), "ratio": round(ratio, 2),
                         "z": round(z, 1), "excess_%": round(excess, 2)})
        print(pd.DataFrame(rows).to_string(index=False))

    for by in ("airline", "origin"):
        if by in df.columns:
            t = table(df, by)
            print(f"\nBy {by} (groups with >= {MIN_FLIGHTS:,} flights), highest ratio first:")
            print(t.head(15).to_string(index=False))
            flagged = t[(t["ratio"] > 1.2) & (t["z"] > 4)][by].head(5)
            for key in flagged:
                bars(df.loc[df[by] == key, "delay"], f"{key}: flights by delay minute")

    print("\nHow to read it: a ratio near 1 means 0 sits on the early-side trend (no copying).")
    print("A ratio clearly above 1 with a high z, in specific airports or airlines, means delay 0")
    print("is over-recorded there: a localised copied-schedule pattern, like Rome. In the bars,")
    print("a copy shows as one bar at 0 sticking out above a smooth early-side slope.")


if __name__ == "__main__":
    main()