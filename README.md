# Systematic Trading in French Power Futures

A quantitative trading project on EEX French annual baseload futures, motivated by nuclear reactor availability as a driver of slow price discovery. The strategy tests momentum signals across five lookback horizons and sizes positions using dynamic half-Kelly.

## Hypothesis

France generates roughly 70% of its electricity from nuclear power. Reactor availability information — outage announcements, EDF capacity updates, revision schedules — arrives gradually and is incorporated slowly into annual futures prices. A small participant base and thin trading slow price discovery further.

**If information friction creates short-run momentum, we should see positive predictability at 1–10 day horizons that weakens or reverses at longer windows as prices converge to fundamental value.**

## Project Highlights

- Built a roll-adjusted front-annual futures series from 25 French annual contracts (Cal-2012 to Cal-2036), with clean handling of roll events and the 2021–2022 energy crisis
- Tested momentum signals at five horizons (1, 5, 10, 20, 60 days) in-sample (2012–2019), ranked by Sharpe and t-statistic
- The 1-day signal won with a Sharpe of 1.28 and t-stat of 3.60 — short-horizon follow, 60-day reversal, confirming the hypothesis
- Compared fixed position sizing (calibrated to €60k max drawdown) against dynamic half-Kelly (rolling 60-day window, lagged one day to avoid look-ahead bias)
- Out-of-sample validation (2023–2025): Sharpe 2.04, max drawdown €6,772 — signal holds
- Crisis stress test (2021–2022): both strategies profitable through the most extreme energy shock in a generation, with the 285 MWh fixed strategy staying within the €100k risk budget

## Repository Guide

- `analysis.py`: full analysis — data construction, signal ranking, backtesting, OOS validation, stress test
- `data/france_annual.csv`: EEX daily settlement prices for French annual futures (2011–2026)
- `figures/`: charts produced by the analysis

## Technical Stack

- Python 3.x
- pandas
- numpy
- matplotlib

## Selected Outputs

### Fixed vs Half-Kelly Sizing

![Sizing comparison](figures/sizing_comparison.png)

### Out-of-Sample Performance (2023–2025)

![OOS performance](figures/oos_performance.png)

### Outright vs Calendar Spread

![Outright vs spread](figures/outright_vs_spread.png)

## Reproducing the Analysis

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
python analysis.py
```

## Notes

Settlement prices carry near-zero reported volume; execution at scale is not guaranteed and transaction costs would reduce realised Sharpe ratios. The 2021–2022 energy crisis showed French annual futures can move more than 200 EUR/MWh in a single day — no backtest can fully anticipate the next tail event.
