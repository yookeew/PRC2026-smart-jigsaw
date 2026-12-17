# PRC swap scan

## Method

label = `BLOCK_TIME_UTC_mvt`. References = every other timestamp column: `MVT_TIME_UTC_mvt`, `SCHED_TIME_UTC_mvt`, `LOBT_flt`, `IOBT_flt`, `EOBT_1_flt`, `ARVT_1_flt`, `AOBT_3_flt`, `ARVT_3_flt`. For each (airport, phase, year) group and reference, D = label - ref in whole seconds, over rows where both are present (>= 1000). DEP labels are blank in 2026, so DEP is 2025 only; ARR covers 2025 and 2026 (`data/ranking/final_ranking.parquet`).

- **Test A (copies).** The 50 most frequent D values, at least 10 s apart. near = rows with |D - v| <= 3 s; local = mean rows per second over 10..120 s either side. Expected near = the ring count redistributed by D's seconds-within-minute profile, which is estimated with v +- 120 s left out. sharp = near / expected; Poisson p. With uniform seconds this is exactly the spec's near / (7 local); the spec's version is kept as `sharp_spec`. Flag = BH q < 0.01, sharp > 5 and excess >= 10 rows. share6 = the same excess over +-6 s, which captures copies smeared by the +-5 s jitter some airports carry.
- **Test B (shifts).** 60 s bins. Main hump = the peak of a 5-bin median-filtered histogram, so a one-bin copy spike cannot pose as the hump; W = 2 x its half-width at half maximum, clipped to 3..20 bins. For s in +-3600, +-7200, +-86400, the region peak + s +- (W + 23) is fit by weighted least squares as a quadratic background plus w x (the main hump over +-W, moved by s). w estimates the shifted share. Its SE is inflated for misfit, and z = w / SE. corr = correlation of (window - fitted background) with the main hump over +-W. A plain flank-interpolated background failed on skewed delay humps (the main tail under the window), and a full-width template leaked the main tail into w; this form is biased low, not high. Flag = BH q < 0.01 and corr > 0.7.
- BH over all 13,440 candidates together.

- **Context.** For each flagged candidate, the reference's position relative to the actual movement (ref - MVT, or SCHED - MVT when ref is MVT) inside vs outside the candidate, and the candidate's rate per decile of that context. This is the PRC analogue of HSV snapping only small delays.

## Timestamp columns and resolution

Cell = share of values on :00 / share within +-5 s of a whole minute (2025). Uniform seconds give 0.02 / 0.18; a whole-minute column gives 1.00 / 1.00; minute + +-5 s jitter gives about 0.08 / 1.00.

| apt | phase | MVT | BLOCK | SCHED | LOBT | IOBT | EOBT_1 | ARVT_1 | AOBT_3 | ARVT_3 |
|---|---|---|---|---|---|---|---|---|---|---|
| EDDF | ARR | 0.02/0.18 | 0.02/0.19 | 1.00/1.00 | 0.98/0.98 | 1.00/1.00 | 0.98/0.98 | 0.02/0.18 | 0.90/0.92 | 0.02/0.18 |
| EDDF | DEP | 0.02/0.19 | 0.02/0.18 | 1.00/1.00 | 1.00/1.00 | 1.00/1.00 | 1.00/1.00 | 0.02/0.18 | 0.99/0.99 | 0.30/0.42 |
| EDDM | ARR | 0.08/0.92 | 0.08/0.92 | 1.00/1.00 | 0.98/0.98 | 1.00/1.00 | 0.98/0.98 | 0.02/0.18 | 0.94/0.95 | 0.02/0.19 |
| EDDM | DEP | 0.08/0.92 | 0.08/0.92 | 1.00/1.00 | 1.00/1.00 | 1.00/1.00 | 1.00/1.00 | 0.02/0.18 | 1.00/1.00 | 0.31/0.43 |
| EGLL | ARR | 0.08/0.92 | 0.08/0.92 | 1.00/1.00 | 0.98/0.98 | 1.00/1.00 | 0.98/0.98 | 0.02/0.18 | 0.92/0.93 | 0.57/0.65 |
| EGLL | DEP | 0.08/0.92 | 0.08/0.92 | 1.00/1.00 | 1.00/1.00 | 1.00/1.00 | 1.00/1.00 | 0.02/0.18 | 1.00/1.00 | 0.23/0.36 |
| EHAM | ARR | 0.02/0.19 | 0.02/0.20 | 1.00/1.00 | 0.95/0.96 | 1.00/1.00 | 0.95/0.96 | 0.02/0.18 | 0.92/0.93 | 0.02/0.18 |
| EHAM | DEP | 0.02/0.19 | 0.02/0.19 | 1.00/1.00 | 1.00/1.00 | 1.00/1.00 | 1.00/1.00 | 0.02/0.18 | 0.84/0.85 | 0.29/0.41 |
| LEBL | ARR | 0.02/0.18 | 0.08/0.91 | 1.00/1.00 | 0.98/0.98 | 1.00/1.00 | 0.98/0.98 | 0.02/0.18 | 0.95/0.96 | 0.36/0.47 |
| LEBL | DEP | 0.02/0.18 | 0.08/0.92 | 1.00/1.00 | 0.99/0.99 | 1.00/1.00 | 0.99/0.99 | 0.02/0.18 | 1.00/1.00 | 0.31/0.43 |
| LEMD | ARR | 0.02/0.18 | 0.08/0.92 | 1.00/1.00 | 0.98/0.98 | 1.00/1.00 | 0.98/0.98 | 0.02/0.18 | 0.89/0.91 | 0.82/0.84 |
| LEMD | DEP | 0.02/0.18 | 0.08/0.92 | 1.00/1.00 | 0.99/1.00 | 1.00/1.00 | 0.99/1.00 | 0.02/0.18 | 1.00/1.00 | 0.25/0.38 |
| LFPG | ARR | 0.08/0.92 | 0.08/0.92 | 1.00/1.00 | 0.98/0.99 | 1.00/1.00 | 0.98/0.99 | 0.02/0.18 | 0.88/0.90 | 0.82/0.84 |
| LFPG | DEP | 0.08/0.92 | 0.08/0.92 | 1.00/1.00 | 1.00/1.00 | 1.00/1.00 | 1.00/1.00 | 0.02/0.18 | 1.00/1.00 | 0.23/0.36 |
| LIRF | ARR | 0.08/0.92 | 0.08/0.92 | 1.00/1.00 | 0.99/0.99 | 1.00/1.00 | 0.99/0.99 | 0.02/0.18 | 0.91/0.93 | 0.79/0.82 |
| LIRF | DEP | 0.08/0.92 | 0.08/0.92 | 1.00/1.00 | 1.00/1.00 | 1.00/1.00 | 1.00/1.00 | 0.02/0.18 | 1.00/1.00 | 0.42/0.52 |
| LSZH | ARR | 0.02/0.18 | 0.02/0.19 | 1.00/1.00 | 0.97/0.98 | 1.00/1.00 | 0.97/0.98 | 0.02/0.18 | 0.94/0.95 | 0.02/0.19 |
| LSZH | DEP | 0.02/0.19 | 0.02/0.21 | 1.00/1.00 | 1.00/1.00 | 1.00/1.00 | 1.00/1.00 | 0.02/0.18 | 1.00/1.00 | 0.33/0.44 |
| LTFM | ARR | 0.08/0.92 | 0.08/0.92 | 1.00/1.00 | 0.99/1.00 | 1.00/1.00 | 0.99/1.00 | 0.02/0.18 | 0.79/0.83 | 0.99/0.99 |
| LTFM | DEP | 0.08/0.92 | 0.08/0.92 | 1.00/1.00 | 0.99/0.99 | 1.00/1.00 | 0.99/0.99 | 0.02/0.18 | 0.99/0.99 | 0.37/0.48 |

## LIRF acceptance check

**PASS**: found without being told: LIRF DEP 2025, ref SCHED, copy at offset +0 s, flagged=True (sharp 7.2, q 0.0e+00). Rows inside the copy (|D - v| <= 6 s): **18.1%** of 160,704 departures, against the ~18% reference (`reports/lirf_investigation.md`: |BLOCK - SCHED| < 30 s = 18.1%). After subtracting the background estimated from the neighbouring minute-teeth (flights that genuinely pushed back in their scheduled minute), the excess is 15.6%.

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

## Flagged copies

11 flagged. ctx = ref - MVT in minutes (SCHED - MVT for ref = MVT): p5 / p50 / p95 for rows in the candidate vs all other rows. delay_in_p50 = median MVT - SCHED of the candidate rows.

| apt | phase | year | ref | same_as | offset_s | n | sharp | share6_raw | share6 | q | ctx_in_p5 | ctx_in_p50 | ctx_in_p95 | ctx_out_p5 | ctx_out_p50 | ctx_out_p95 | delay_in_p50 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| LIRF | DEP | 2025 | SCHED |  | 0 | 160704 | 7.2 | 18.10% | 15.58% | 0.0e+00 | -64 | -19 | -10 | -87 | -26 | -6 | 19 |
| LIRF | DEP | 2025 | IOBT | SCHED,LOBT | 0 | 159216 | 5.1 | 17.68% | 14.22% | 0.0e+00 | -35 | -18 | -10 | -46 | -22 | -5 | 19 |
| LIRF | DEP | 2025 | LOBT | SCHED,IOBT | 0 | 159216 | 5.1 | 17.67% | 14.21% | 0.0e+00 | -35 | -18 | -10 | -46 | -22 | -5 | 19 |
| LIRF | ARR | 2025 | SCHED |  | 0 | 160504 | 5.3 | 10.08% | 8.18% | 0.0e+00 | 4 | 14 | 37 | -51 | 10 | 34 | -14 |
| LIRF | ARR | 2026 | SCHED |  | 0 | 52033 | 5.1 | 9.55% | 7.72% | 0.0e+00 | 3 | 14 | 37 | -62 | 10 | 34 | -14 |
| LSZH | DEP | 2025 | SCHED | LOBT,IOBT,EOBT_1 | 180 | 134907 | 5.9 | 3.90% | 3.20% | 0.0e+00 | -25 | -16 | -10 | -71 | -23 | -6 | 16 |
| LSZH | ARR | 2026 | MVT |  | 6 | 44850 | 12.2 | 0.16% | 0.15% | 4.5e-27 | -48 | 1 | 25 | -58 | 0 | 23 | -1 |
| LSZH | ARR | 2025 | MVT |  | 6 | 134691 | 11.6 | 0.14% | 0.13% | 1.0e-76 | -39 | 0 | 22 | -48 | 2 | 24 | -0 |
| LSZH | ARR | 2026 | MVT |  | -7 | 44850 | 12.3 | 0.12% | 0.11% | 1.8e-24 | -24 | -0 | 49 | -58 | 0 | 23 | 0 |
| LIRF | DEP | 2025 | LOBT | IOBT | -1499 | 159216 | 5.5 | 0.13% | 0.11% | 1.0e-48 | -60 | -24 | -2 | -44 | -21 | -6 | 50 |
| LIRF | DEP | 2025 | IOBT | LOBT | -1499 | 159216 | 5.6 | 0.13% | 0.11% | 1.0e-48 | -60 | -24 | -2 | -44 | -21 | -6 | 50 |

## Flagged shifts

2 flagged. bg_frac = background share of the rows in the shifted window, so the context ranges for shifts are diluted by that much.

| apt | phase | year | ref | offset_s | W_bins | n | window | background | share | share_se | corr | z | q | bg_frac | ctx_in_p50 | ctx_out_p50 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| LIRF | ARR | 2025 | ARVT_3 | 7200 | 8 | 159911 | 67 | 6 | 0.03% | 0.01% | 0.85 | 5.5 | 3.0e-07 | 9% | 0 | 0 |
| LIRF | ARR | 2025 | MVT | 7200 | 6 | 160504 | 66 | 6 | 0.03% | 0.01% | 0.79 | 5.5 | 2.9e-07 | 9% | 12 | 11 |

## Shifts rejected: cross-airport references only

20 shift candidates pass q and corr but only against references at the far end of the flight (ARVT_* for departures; LOBT/IOBT/EOBT_1/AOBT_3 for arrivals). There D is a flight duration, and route lengths cluster about an hour apart. A real label shift would also show against the same-airport references, and it does not.

| apt | phase | year | ref | offset_s | share | corr | z | q |
|---|---|---|---|---|---|---|---|---|
| LEMD | DEP | 2025 | ARVT_1 | -3600 | 37.08% | 0.97 | 14.4 | 1.6e-45 |
| LEMD | DEP | 2025 | ARVT_3 | -3600 | 35.92% | 0.94 | 19.6 | 2.2e-83 |
| LIRF | ARR | 2025 | EOBT_1 | 3600 | 20.81% | 0.75 | 6.0 | 2.1e-08 |
| LIRF | ARR | 2025 | LOBT | 3600 | 20.05% | 0.72 | 5.3 | 9.5e-07 |
| LIRF | DEP | 2025 | ARVT_3 | -3600 | 17.98% | 0.76 | 9.4 | 9.6e-20 |
| EDDF | DEP | 2025 | ARVT_1 | -3600 | 9.89% | 0.82 | 7.4 | 2.0e-12 |
| EDDF | DEP | 2025 | ARVT_3 | -3600 | 9.22% | 0.87 | 5.5 | 3.2e-07 |
| LIRF | DEP | 2025 | ARVT_3 | -7200 | 9.13% | 0.94 | 8.4 | 7.5e-16 |
| LIRF | DEP | 2025 | ARVT_1 | -7200 | 8.28% | 0.94 | 8.4 | 8.8e-16 |
| EDDF | ARR | 2025 | AOBT_3 | 7200 | 7.98% | 0.87 | 4.7 | 1.8e-05 |
| EDDM | ARR | 2026 | AOBT_3 | 3600 | 7.52% | 0.78 | 5.1 | 2.2e-06 |
| EDDF | ARR | 2026 | AOBT_3 | 7200 | 7.01% | 0.73 | 3.9 | 6.0e-04 |
| EDDM | ARR | 2026 | EOBT_1 | 3600 | 6.66% | 0.79 | 4.5 | 4.2e-05 |
| EDDF | ARR | 2026 | IOBT | 7200 | 6.64% | 0.73 | 7.4 | 1.1e-12 |
| EDDM | ARR | 2026 | LOBT | 3600 | 6.05% | 0.78 | 4.0 | 3.6e-04 |
| EDDF | ARR | 2025 | EOBT_1 | 7200 | 5.68% | 0.92 | 4.9 | 7.9e-06 |
| EDDM | ARR | 2026 | IOBT | 3600 | 5.51% | 0.76 | 3.6 | 1.9e-03 |
| EDDF | ARR | 2025 | IOBT | 7200 | 4.94% | 0.86 | 3.9 | 7.5e-04 |
| EDDM | ARR | 2025 | AOBT_3 | 3600 | 4.81% | 0.87 | 3.8 | 1.1e-03 |
| EDDF | ARR | 2025 | LOBT | 7200 | 4.40% | 0.83 | 3.5 | 2.9e-03 |

## Per airport and column (final flags)

Each cell lists flagged items as test, offset, share.

| apt | phase | year | SCHED | IOBT | MVT | ARVT_3 | LOBT |
|---|---|---|---|---|---|---|---|
| LIRF | ARR | 2025 | copy +0s 8.2% |  | shift +7200s 0.0% | shift +7200s 0.0% |  |
| LIRF | ARR | 2026 | copy +0s 7.7% |  |  |  |  |
| LIRF | DEP | 2025 | copy +0s 15.6% | copy +0s 14.2%; copy -1499s 0.1% |  |  | copy +0s 14.2%; copy -1499s 0.1% |
| LSZH | ARR | 2025 |  |  | copy +6s 0.1% |  |  |
| LSZH | ARR | 2026 |  |  | copy +6s 0.1%; copy -7s 0.1% |  |  |
| LSZH | DEP | 2025 | copy +180s 3.2% |  |  |  |  |

## False-alarm patterns

- Copies the spec's sharp (near / 7 local) would flag but the seconds-profile test does not: 526. These are teeth of the 60 s comb that whole-minute or +-5 s-jittered timestamps put on D, not copies.

## Plots

![LIRF DEP 2025 SCHED copy +0](plots/LIRF_DEP_2025_SCHED_copy_+0.png)
![LIRF DEP 2025 LOBT copy +0](plots/LIRF_DEP_2025_LOBT_copy_+0.png)
![LIRF DEP 2025 LOBT copy -1499](plots/LIRF_DEP_2025_LOBT_copy_-1499.png)
![LIRF DEP 2025 IOBT copy +0](plots/LIRF_DEP_2025_IOBT_copy_+0.png)
![LIRF DEP 2025 IOBT copy -1499](plots/LIRF_DEP_2025_IOBT_copy_-1499.png)
![LIRF ARR 2025 MVT shift +7200](plots/LIRF_ARR_2025_MVT_shift_+7200.png)
![LIRF ARR 2025 SCHED copy +0](plots/LIRF_ARR_2025_SCHED_copy_+0.png)
![LIRF ARR 2025 ARVT_3 shift +7200](plots/LIRF_ARR_2025_ARVT_3_shift_+7200.png)
![LSZH DEP 2025 SCHED copy +180](plots/LSZH_DEP_2025_SCHED_copy_+180.png)
![LSZH ARR 2025 MVT copy +6](plots/LSZH_ARR_2025_MVT_copy_+6.png)
![LIRF ARR 2026 SCHED copy +0](plots/LIRF_ARR_2026_SCHED_copy_+0.png)
![LSZH ARR 2026 MVT copy +6](plots/LSZH_ARR_2026_MVT_copy_+6.png)
![LSZH ARR 2026 MVT copy -7](plots/LSZH_ARR_2026_MVT_copy_-7.png)

## Groups

| apt | phase | year | rows | with_label |
|---|---|---|---|---|
| EDDF | ARR | 2025 | 230122 | 230122 |
| EDDF | ARR | 2026 | 70603 | 70603 |
| EDDF | DEP | 2025 | 230141 | 230141 |
| EDDF | DEP | 2026 | 70671 | 0 |
| EDDM | ARR | 2025 | 167323 | 167322 |
| EDDM | ARR | 2026 | 50819 | 50819 |
| EDDM | DEP | 2025 | 167334 | 167334 |
| EDDM | DEP | 2026 | 50872 | 0 |
| EGLL | ARR | 2025 | 239511 | 239511 |
| EGLL | ARR | 2026 | 77214 | 77214 |
| EGLL | DEP | 2025 | 239546 | 239546 |
| EGLL | DEP | 2026 | 77221 | 0 |
| EHAM | ARR | 2025 | 247706 | 247706 |
| EHAM | ARR | 2026 | 75828 | 75828 |
| EHAM | DEP | 2025 | 247951 | 247951 |
| EHAM | DEP | 2026 | 75865 | 0 |
| LEBL | ARR | 2025 | 179081 | 179081 |
| LEBL | ARR | 2026 | 59155 | 59155 |
| LEBL | DEP | 2025 | 179705 | 179705 |
| LEBL | DEP | 2026 | 59314 | 0 |
| LEMD | ARR | 2025 | 211091 | 211091 |
| LEMD | ARR | 2026 | 72394 | 72394 |
| LEMD | DEP | 2025 | 212242 | 212242 |
| LEMD | DEP | 2026 | 72480 | 0 |
| LFPG | ARR | 2025 | 238835 | 238835 |
| LFPG | ARR | 2026 | 77324 | 77324 |
| LFPG | DEP | 2025 | 239552 | 239552 |
| LFPG | DEP | 2026 | 77520 | 0 |
| LIRF | ARR | 2025 | 160504 | 160504 |
| LIRF | ARR | 2026 | 52033 | 52033 |
| LIRF | DEP | 2025 | 160704 | 160704 |
| LIRF | DEP | 2026 | 52146 | 0 |
| LSZH | ARR | 2025 | 134691 | 134691 |
| LSZH | ARR | 2026 | 44850 | 44850 |
| LSZH | DEP | 2025 | 134907 | 134907 |
| LSZH | DEP | 2026 | 44908 | 0 |
| LTFM | ARR | 2025 | 273886 | 273886 |
| LTFM | ARR | 2026 | 90187 | 90187 |
| LTFM | DEP | 2025 | 272965 | 272965 |
| LTFM | DEP | 2026 | 89793 | 0 |

