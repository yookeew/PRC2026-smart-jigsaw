# BTS zero-spike station scan

Files: 12 monthly CSVs from `usaBTSdata`. Station = (airport, carrier) with >= 500 flights; delays are the signed `DepDelay` / `ArrDelay` in whole minutes.

## Tests

- **Main (peer baseline).** share0 = c[0] / sum(c[-8..0]), compared with the same carrier's pooled share at its other stations (leave-station-out). Overdispersion between stations is fit by moments on those peers, and the test is a one-sided beta-binomial upper tail. It needs >= 5 peer stations. Flag = BH q < 0.01 and c[0] > c[-1].
- **Cross-check (fit).** Quadratic on -8..-1 extrapolated to 0, with Var = expected + sigma^2 * h0 (h0 = 1.95). Flag = BH q < 0.01, c[0] > c[-1] and ratio > 1.3.
- **Sensitivity (fit6).** The same with the quadratic on -6..-1 (h0 = 3.20).
- **Literal spec.** Poisson p on the -8..-1 fit, kept as `flag_spec` in `candidates.csv` only.

## DEP

6,903,028 flights with a signed delay; 1194 stations; 0 have too few same-carrier peers for the main test. Flagged: **main 2**, fit 2, fit6 1 (literal Poisson spec: 89).

### Reference check (main flag)
- PASS: HSV should be flagged -> flagged stations: OH, MQ (of 4 tested)
- PASS: MFE should be clean -> flagged: none (of 4 tested)
- PASS: LNK should be clean -> flagged: none (of 1 tested)
- PASS: carrier OH should be clean outside HSV -> flagged stations: none (of 79 tested)

### Reference check (fit cross-check)
- PASS: HSV should be flagged -> flagged stations: OH, MQ (of 4 tested)
- PASS: MFE should be clean -> flagged: none (of 4 tested)
- PASS: LNK should be clean -> flagged: none (of 1 tested)
- PASS: carrier OH should be clean outside HSV -> flagged stations: none (of 79 tested)

### Main-flagged stations (sorted by excess over the peer baseline)

| airport | carrier | flights | c-1 | c+0 | share0 | base_share | share_ratio | excess_bb | q_bb | flag_fit | flag_fit6 | pattern |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| HSV | OH | 2351 | 58 | 210 | 23.57% | 4.72% | 5.00 | 168 | 5.6e-10 | True | True | one period: months 1-9 (9/12); absent in [10, 11, 12] |
| HSV | MQ | 1384 | 90 | 213 | 28.67% | 7.05% | 4.07 | 161 | 5.6e-10 | True | False | one period: months 1-10 (10/12); absent in [11, 12] |

### Agreement: main vs fit

| | flag_fit=yes | flag_fit=no |
|---|---|---|
| flag=yes | 2 | 0 |
| flag=no | 0 | 1192 |

### Sensitivity: fit window -8..-1 vs -6..-1

| | flag_fit6=yes | flag_fit6=no |
|---|---|---|
| flag_fit=yes | 1 | 1 |
| flag_fit=no | 0 | 1192 |

Disagreements:

| airport | carrier | flights | c-6 | c-5 | c-4 | c-3 | c-2 | c-1 | c+0 | expected | z | q | expected6 | z6 | q6 | flag | flag_fit | flag_fit6 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| HSV | MQ | 1384 | 67 | 72 | 51 | 88 | 54 | 90 | 213 | 82 | 5.4 | 1.8e-05 | 97 | 3.3 | 1.3e-01 | True | True | False |

### Plots (stations flagged by any test)

![DEP HSV OH](plots/DEP_HSV_OH.png)
![DEP HSV MQ](plots/DEP_HSV_MQ.png)

### Near misses on the main test (c[0] > c[-1], lowest q_bb first)

| airport | carrier | flights | c-2 | c-1 | c+0 | c+1 | share0 | base_share | rho | q_bb | expected | z | q | flag | flag_fit |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| MSY | F9 | 544 | 13 | 14 | 27 | 7 | 19.57% | 7.97% | 0.0017 | 4.0e-02 | 16 | 1.7 | 2.8e-01 | False | False |
| BNA | AS | 1214 | 54 | 47 | 66 | 29 | 14.35% | 7.74% | 0.0018 | 1.1e-01 | 39 | 2.2 | 1.8e-01 | False | False |
| PHL | NK | 3447 | 196 | 189 | 207 | 49 | 12.71% | 6.69% | 0.0033 | 1.1e-01 | 180 | 1.2 | 3.8e-01 | False | False |
| MKE | UA | 676 | 45 | 31 | 41 | 22 | 15.41% | 7.02% | 0.0033 | 1.1e-01 | 38 | 0.2 | 6.5e-01 | False | False |
| FLL | AS | 707 | 41 | 31 | 44 | 25 | 14.57% | 7.75% | 0.0019 | 1.5e-01 | 26 | 1.9 | 2.4e-01 | False | False |
| XNA | AA | 1237 | 55 | 59 | 72 | 22 | 12.35% | 6.77% | 0.0024 | 1.9e-01 | 58 | 1.0 | 4.2e-01 | False | False |
| EYW | DL | 1450 | 42 | 53 | 69 | 24 | 13.02% | 8.16% | 0.0013 | 2.5e-01 | 36 | 2.7 | 1.2e-01 | False | False |
| AUS | NK | 1097 | 52 | 63 | 67 | 33 | 12.91% | 6.76% | 0.0039 | 3.0e-01 | 56 | 0.8 | 4.9e-01 | False | False |
| ROC | OO | 633 | 35 | 27 | 32 | 14 | 11.35% | 5.53% | 0.0029 | 3.0e-01 | 21 | 1.3 | 3.7e-01 | False | False |
| MEM | G4 | 519 | 18 | 13 | 21 | 6 | 14.89% | 6.76% | 0.0031 | 3.0e-01 | 13 | 1.2 | 3.7e-01 | False | False |

## ARR

6,879,484 flights with a signed delay; 1195 stations; 0 have too few same-carrier peers for the main test. Flagged: **main 0**, fit 0, fit6 0 (literal Poisson spec: 75).

### Reference check (main flag)
- info: HSV arrivals (reference is DEP-only): MQ (c-1=27, c0=29, q_bb=1), OO (c-1=50, c0=31, q_bb=1), OH (c-1=33, c0=34, q_bb=1), DL (c-1=36, c0=30, q_bb=1)
- PASS: MFE should be clean -> flagged: none (of 4 tested)
- PASS: LNK should be clean -> flagged: none (of 1 tested)
- PASS: carrier OH should be clean outside HSV -> flagged stations: none (of 79 tested)

### Reference check (fit cross-check)
- info: HSV arrivals (reference is DEP-only): MQ (c-1=27, c0=29, q_bb=1), OO (c-1=50, c0=31, q_bb=1), OH (c-1=33, c0=34, q_bb=1), DL (c-1=36, c0=30, q_bb=1)
- PASS: MFE should be clean -> flagged: none (of 4 tested)
- PASS: LNK should be clean -> flagged: none (of 1 tested)
- PASS: carrier OH should be clean outside HSV -> flagged stations: none (of 79 tested)

### Agreement: main vs fit

| | flag_fit=yes | flag_fit=no |
|---|---|---|
| flag=yes | 0 | 0 |
| flag=no | 0 | 1195 |

### Sensitivity: fit window -8..-1 vs -6..-1

| | flag_fit6=yes | flag_fit6=no |
|---|---|---|
| flag_fit=yes | 0 | 0 |
| flag_fit=no | 0 | 1195 |

### Near misses on the main test (c[0] > c[-1], lowest q_bb first)

| airport | carrier | flights | c-2 | c-1 | c+0 | c+1 | share0 | base_share | rho | q_bb | expected | z | q | flag | flag_fit |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| LAX | WN | 24584 | 513 | 467 | 533 | 407 | 10.33% | 8.62% | 0.0004 | 7.7e-01 | 423 | 2.5 | 4.4e-01 | False | False |
| MIA | DL | 11038 | 163 | 204 | 218 | 183 | 11.05% | 8.68% | 0.0007 | 7.7e-01 | 181 | 1.3 | 7.9e-01 | False | False |
| DFW | OH | 17170 | 282 | 269 | 302 | 259 | 10.71% | 9.12% | 0.0002 | 7.7e-01 | 259 | 1.1 | 8.4e-01 | False | False |
| SEA | AA | 6029 | 82 | 98 | 108 | 91 | 11.78% | 9.12% | 0.0001 | 7.7e-01 | 85 | 1.4 | 7.8e-01 | False | False |
| PBI | B6 | 8633 | 117 | 125 | 134 | 107 | 11.06% | 9.05% | 0.0000 | 7.7e-01 | 110 | 1.0 | 8.4e-01 | False | False |
| PIT | UA | 3560 | 74 | 74 | 97 | 71 | 11.92% | 9.05% | 0.0003 | 7.7e-01 | 70 | 1.8 | 6.9e-01 | False | False |
| MIA | NK | 4415 | 77 | 57 | 80 | 62 | 12.05% | 9.10% | 0.0004 | 7.7e-01 | 61 | 1.1 | 8.4e-01 | False | False |
| ACY | NK | 2637 | 42 | 42 | 61 | 56 | 12.35% | 9.11% | 0.0004 | 7.7e-01 | 33 | 2.6 | 4.2e-01 | False | False |
| SDF | OO | 1833 | 53 | 31 | 55 | 35 | 12.82% | 9.23% | 0.0006 | 7.7e-01 | 27 | 2.2 | 5.3e-01 | False | False |
| MCI | YX | 1543 | 26 | 20 | 39 | 34 | 14.08% | 8.60% | 0.0004 | 7.7e-01 | 21 | 2.0 | 5.3e-01 | False | False |

## HSV before/after (departures, Jan-Sep 2025 vs Oct-Dec 2025)

Expected counts per minute use the carrier's other stations in the same months for the shape, scaled to HSV's own +8..+25 min count. Those minutes are assumed untouched by snapping, and HSV runs about 2x later than the network, so an early-side anchor would overstate every late minute. kept = observed / expected; missing = expected - observed. If flights were moved from +1..+K to 0, the gain at 0 should equal the missing count over +1..+K.

| station | period | gain at 0 | kept +1..+3 | missing +1..+3 | kept +4..+7 | missing +4..+7 | missing +1..+7 |
|---|---|---|---|---|---|---|---|
| HSV/OH | Jan-Sep | 144 +- 15 | 0.09 | 94 +- 7 | 0.58 | 44 +- 10 | 138 +- 15 |
| HSV/OH | Oct-Dec | 0 +- 4 | 0.83 | 3 +- 5 | 0.77 | 5 +- 5 | 8 +- 8 |
| HSV/MQ | Jan-Sep | 114 +- 15 | 0.14 | 55 +- 6 | 0.54 | 32 +- 8 | 87 +- 12 |
| HSV/MQ | Oct-Dec | 13 +- 6 | 0.50 | 7 +- 3 | 1.20 | -3 +- 5 | 4 +- 7 |

Per minute (-2..+8):

| carrier | period | minute | observed | expected | kept |
|---|---|---|---|---|---|
| OH | Jan-Sep | -2 | 66 | 85.1 | 0.78 |
| OH | Jan-Sep | -1 | 44 | 67.0 | 0.66 |
| OH | Jan-Sep | 0 | 199 | 55.3 | 3.60 |
| OH | Jan-Sep | 1 | 4 | 36.5 | 0.11 |
| OH | Jan-Sep | 2 | 3 | 34.9 | 0.09 |
| OH | Jan-Sep | 3 | 2 | 31.4 | 0.06 |
| OH | Jan-Sep | 4 | 8 | 29.6 | 0.27 |
| OH | Jan-Sep | 5 | 16 | 27.0 | 0.59 |
| OH | Jan-Sep | 6 | 16 | 25.9 | 0.62 |
| OH | Jan-Sep | 7 | 21 | 22.8 | 0.92 |
| OH | Jan-Sep | 8 | 19 | 22.2 | 0.86 |
| OH | Oct-Dec | -2 | 10 | 15.7 | 0.64 |
| OH | Oct-Dec | -1 | 14 | 12.0 | 1.17 |
| OH | Oct-Dec | 0 | 11 | 10.7 | 1.03 |
| OH | Oct-Dec | 1 | 5 | 7.1 | 0.70 |
| OH | Oct-Dec | 2 | 8 | 6.3 | 1.27 |
| OH | Oct-Dec | 3 | 3 | 5.9 | 0.50 |
| OH | Oct-Dec | 4 | 5 | 5.7 | 0.88 |
| OH | Oct-Dec | 5 | 1 | 4.8 | 0.21 |
| OH | Oct-Dec | 6 | 2 | 5.1 | 0.39 |
| OH | Oct-Dec | 7 | 7 | 4.0 | 1.77 |
| OH | Oct-Dec | 8 | 3 | 4.2 | 0.71 |
| MQ | Jan-Sep | -2 | 41 | 127.5 | 0.32 |
| MQ | Jan-Sep | -1 | 60 | 99.0 | 0.61 |
| MQ | Jan-Sep | 0 | 185 | 71.3 | 2.59 |
| MQ | Jan-Sep | 1 | 0 | 22.7 | 0.00 |
| MQ | Jan-Sep | 2 | 6 | 20.5 | 0.29 |
| MQ | Jan-Sep | 3 | 3 | 20.8 | 0.14 |
| MQ | Jan-Sep | 4 | 6 | 19.0 | 0.32 |
| MQ | Jan-Sep | 5 | 9 | 18.9 | 0.48 |
| MQ | Jan-Sep | 6 | 14 | 16.3 | 0.86 |
| MQ | Jan-Sep | 7 | 9 | 16.0 | 0.56 |
| MQ | Jan-Sep | 8 | 15 | 15.2 | 0.99 |
| MQ | Oct-Dec | -2 | 13 | 25.9 | 0.50 |
| MQ | Oct-Dec | -1 | 30 | 21.0 | 1.43 |
| MQ | Oct-Dec | 0 | 28 | 15.2 | 1.84 |
| MQ | Oct-Dec | 1 | 0 | 4.9 | 0.00 |
| MQ | Oct-Dec | 2 | 3 | 4.6 | 0.65 |
| MQ | Oct-Dec | 3 | 4 | 4.5 | 0.89 |
| MQ | Oct-Dec | 4 | 5 | 3.9 | 1.28 |
| MQ | Oct-Dec | 5 | 6 | 4.1 | 1.46 |
| MQ | Oct-Dec | 6 | 6 | 3.7 | 1.63 |
| MQ | Oct-Dec | 7 | 1 | 3.3 | 0.31 |
| MQ | Oct-Dec | 8 | 1 | 3.0 | 0.33 |

![HSV before/after](plots/HSV_before_after.png)

