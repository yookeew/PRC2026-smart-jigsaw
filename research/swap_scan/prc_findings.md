## What the scanner found

The scanner was not told about LIRF or any other airport; every item below came out of the generic scan. The interpretations come from follow-up checks on the flagged rows.

**1. LIRF departures: off-block copied from the schedule (the known "echo").** Found at offset 0 s against `SCHED`. 18.1% of 2025 departures are inside the copy, and 15.6% is the excess above the background of flights that genuinely pushed back in their scheduled minute. `LOBT` and `IOBT` are flagged at the same offset only because they equal `SCHED` on those rows (`same_as`).
- **Depends on the true value, like HSV.** The echo rate is 32-37% when the schedule is 14-20 min before takeoff, i.e. a small pushback delay. It falls to 7-10% for long delays and for flights taking off within 10 min of schedule.
- **Small delays are pulled in.** The +1 min tooth of BLOCK - SCHED holds 2,010 rows against 5,900 at -1 min and 3,400-3,800 at +2/+3 min.

**2. LIRF arrivals: in-block copied from the scheduled arrival (new).** Offset 0 s against `SCHED`: 10.1% of 2025 arrivals (8.2% above background) and 9.6% of 2026 arrivals. It occurs only when the flight landed before schedule (0% in every decile where SCHED - landing <= 0, 11-26% where it is > 0). An early arrival's in-block is recorded as the scheduled arrival time, so the recorded taxi-in absorbs the early arrival.

**3. LSZH departures: off-block = schedule + 3 min (new).** Offset +180 s against `SCHED` (and `LOBT`/`IOBT`/`EOBT_1`, which equal `SCHED` on those rows): 3.9% of departures.
- The copied values sit in a flat 174..185 s band. That is the same +-5 s jitter seen on whole-minute timestamps elsewhere, although LSZH block times are otherwise second-resolution, so these values come from a different, whole-minute source.
- 70% of the rows belong to one (anonymised) operator and 15% to another, steady in every month.
- Delays of about 4-5 min (D = 230..300 s) are depleted, so as at HSV, real small delays seem to be snapped to the default.
- Rate peaks (10-12%) when the schedule is 13-19 min before takeoff.

**4. LIRF arrivals: in-block = landing + 2 h (new, small).** 66 rows in 2025 (48 within +-8 min of +2 h). Found against both `MVT` and `ARVT_3`, which rules out a route-length artefact. 47 of the 48 fall in March-October, when Rome is UTC+2, so these in-block times were written in local summer time. A smaller cluster near +1 h (197 rows, every month) may be the winter-time analogue, but it overlaps the genuine long taxi-in tail and is not flagged.

**5. LSZH arrivals: in-block within about 7 s of landing (small).** Copies at +6 s and -7 s against `MVT`: 0.12-0.16% of arrivals in both years, i.e. a taxi-in of about zero. The context shows no dependence on the delay. It looks like an occasional fallback that fills in-block from the landing time.

**6. Not a separate swap: LIRF departures at LOBT - 1,499 s.** 212 rows (0.13%). 186 of them are echo rows (BLOCK = SCHED, item 1) whose LOBT is exactly SCHED + 25 min, so this is item 1 seen through a delayed LOBT.

## Surprising

- **Pattern shared with HSV.** Where a copy exists (HSV in the US data; LIRF and LSZH here), the probability of the swap depends on the true value: near-certain for small delays, fading for larger ones. A default value is written when the real one is "close enough". So a swap flag should be a probability conditioned on the delay, not a flat per-airport rate.
- **The scanner needs to know the timestamp resolution.** Whole-minute and +-5 s-jittered timestamps put a regular 60 s pattern on D. The spec's sharp > 5 would have called 564 of those minute-teeth copies; the seconds-profile correction removes all of them.
- **Cross-airport references fake shifts.** Against references at the other end of the flight, D is a flight duration, and route lengths cluster an hour apart. This produced 20 shift candidates up to 37% (LEMD), all rejected because no same-airport reference shows them.
