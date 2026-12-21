# LSZH SCHED + 180 s copy added to the current model: holdout result

Script: `research/swap_scan/copy180_lszh.py`. The pipeline and `data/submissions/` are untouched.

## Setup

- **Current model:** the production chain replayed on the Jan + Jul 2025 holdout
  (`cache/v50/chain_all.parquet`).
- **Copy model:** a LightGBM classifier for P(|d − 180| ≤ 6 s), trained on LSZH rows from the
  10 training months with the production features. Early stopping on 2025-06 chose 97 rounds;
  the model was then refit on all 10 months and predicts the holdout out of sample.
- **Classifier performance:**
  - It is calibrated on the holdout: the top decile predicts 23.2% and observes 21.8%.
  - It is not sharp: 78% of the top-decile rows are not copies.
  - The base rate is 4.0% in train and 3.6% in the holdout.

## Results (22,289 LSZH holdout rows; ΔRMSE in seconds with paired-bootstrap 95% CI)

| variant | LSZH all | copy rows (807) | other rows |
|---|---|---|---|
| current chain | 163.62 | 145.18 | 164.27 |
| full mixture: (1−p)·pred + p·(offset − 180) | +0.30 [+0.12, +0.48] | −11.6 | +0.68 |
| shrunk mixture, α fitted on the other holdout month (0.15 / 0.24) | −0.01 [−0.04, +0.01] | −2.4 | +0.06 |
| ceiling: copy rows known exactly | −2.35 | → 0 | 0 |

## Reading

- **The full mixture hurts.** It assumes `pred` is the mean over non-copied rows. In fact the
  chain was trained with the copied rows in it, so `pred` already contains part of the copy
  effect, and the mixture counts it twice.
  - The gain on the 807 copied rows (about 2.2M s² in total) is smaller than the loss spread over
    the 21k other rows (about 4.8M s²).
- **With the weight cross-fitted, the change is zero.**
- **The most this fix could ever gain is −2.35 s on Zurich.** That is what you would get by
  identifying every copied row perfectly. The copy is real (the current model under-predicts
  copied rows by 85 s on average), but at a 3.6% base rate the features only reach a 22% hit rate
  in the top decile. That is not enough to act on.
- **Verdict:** this is a data-quality finding, not a score gain, and it does not belong in the
  model. The finding is where the copy draws from: true delays of about 4 min are recorded as
  SCHED + 3 min (see `../ipw_real/REPORT.md`).
