# CSA Collateral and Margin Period of Risk: Interest-Rate Swap Exposure: detailed notes

## What it is
Monte Carlo study of how a CSA (daily variation margin, threshold, minimum transfer amount, margin period of risk) shrinks counterparty exposure on a $100M 5-year pay-fixed USD swap struck at par. A one-factor Vasicek short rate is calibrated loosely to the last 5 years of FRED DGS3MO (to 2026-09-24): kappa = 0.620, theta = 5.28%, sigma = 0.58%/yr, r0 = 4.24%; par fixed rate 4.9703%, quarterly payments, 5,000 paths, daily steps, seed 42. The swap is valued exactly on each path with analytic zero-coupon bond prices (floating coupon set at each reset from the simulated rate). Collateral follows the lagged rule E(t) = max(V(t) - C(t - MPOR), 0), two-way, symmetric threshold. CVA uses a flat 2%/yr hazard rate, LGD 60%, pathwise risk-neutral discounting. This is a deliberately simplified model.

## Results
Uncollateralized: peak EE $0.674M, peak PFE95 $1.80M, peak PFE99 $2.30M, CVA $23,213.

| Config (MPOR 10d) | Peak EE | Peak PFE99 | CVA | Reduction EE / PFE99 / CVA |
|---|---|---|---|---|
| Thr $0, MTA $0 | $0.174M | $0.526M | $2,532 | 74% / 77% / 89% |
| Thr $0, MTA $500k | $0.208M | $0.780M | $4,988 | 69% / 66% / 79% |
| Thr $0.5M, MTA $0 | $0.348M | $0.896M | $14,082 | 48% / 61% / 39% |
| Thr $1M, MTA $0 | $0.552M | $1.299M | $20,487 | 18% / 43% / 12% |
| Thr $5M or $20M | $0.674M | $2.30M | $23,213 | 0% (exposure never exceeds threshold) |

- MPOR effect (thr 0, MTA 0), PFE99 reduction / CVA reduction: 5d 81% / 92%; 10d 77% / 89%; 20d 70% / 84%. CVA rises from $1,760 (5d) to $3,645 (20d).
- Limit check: MPOR = 0, threshold 0, MTA 0 gives exactly zero EE, PFE and CVA. At MPOR 1 day, PFE99 is $0.32M; growth with MPOR is roughly like sqrt(MPOR) in the diffusion part.
- Vol sensitivity (0.5x to 2x sigma): uncollateralized CVA $19.7k to $33.0k; thr 0 / MPOR 10d CVA $1.3k to $5.0k; thr $1M CVA $19.4k to $22.1k (threshold protection erodes as vol rises relative to threshold).
- Cash-flow robustness (results_cashflow_adjusted.csv): adding back cash settled inside the MPOR cuts thr-0 / MPOR-10d peak EE from $174k to $68k, PFE99 $526k to $395k, CVA $2,532 to $2,335.

## Tech
Python (numpy, pandas, matplotlib), Vasicek model with exact transition simulation and analytic bond pricing, AR(1) calibration from FRED data, CSA mechanics (VM, threshold, MTA, MPOR), EE/PFE/CVA, sensitivity analysis, reproducible research workflow.

## Limitations
- One-factor Vasicek: rates can go negative, single factor means perfectly correlated curve moves, no basis or OIS/SOFR curve split; the 3M bill is a proxy for the short rate and 5-year calibration is loose (mean reversion 0.62 dampens long-rate vol, so exposures are small, PFE99 about 2.3% of notional).
- Same (risk-neutral) dynamics used for exposure and discounting; no real-world/risk-neutral split for PFE.
- Peak-EE floor at thr 0 comes from quarterly settlement dates: the swap value jumps when a net payment is made and collateral is stale. The headline table uses the spec rule without adjustment; the cash-flow-adjusted rerun shows how much of that is an artifact of treatment.
- MPOR is a fixed number of business days, collateral is cash, no initial margin, no rounding, no dispute or cure lag, no wrong-way risk, symmetric threshold and MTA, no CVA/DVA bilateral effects, constant hazard rate assumed (2%, not calibrated to CDS). MC error not quantified (5,000 paths, one seed); PFE99 uses only about 50 tail paths.
- The specified $5M and $20M thresholds are never breached by this trade, so they show no benefit; $0.5M and $1M were added to make the threshold effect visible.
