# quant-validation-toolkit

Statistical validation, leakage-safe splitting, random-entry baseline calibration, and synthetic bar-vs-tick divergence demos for systematic trading research.

## Goals
- Prevent backtest overfitting and selection bias using **Deflated Sharpe Ratio (DSR)** with explicit trial-count (`N`) accounting.
- Enforce chronological **Dev / Validation / Holdout** splits with purge buffers and **SHA-256 holdout sealing**.
- Benchmark directional strategies against **trade-count-calibrated (`±5%`) random-entry baselines** split by `BUY` / `SELL`.
- Decompose bar-vs-tick simulation differences **exactly** (force-close blind spot, same-exit stop slippage, intra-bar order reversals) on synthetic random-walk data. On a driftless walk only stop slippage is systematically negative; the force-close term averages ~0 and its sign depends on the exit logic.

## Quickstart

```bash
pip install -r requirements.txt
python -m pytest -v
python -m quant_validation.bar_vs_tick_demo
```

See [`docs/METHODOLOGY.md`](docs/METHODOLOGY.md) for pre-registration discipline, effective sample size (`30 bots = 12 signal sets`), the meta-labeling null lesson, and engineering bugs caught during validation.

> **Scope.** The code in this repository runs on synthetic data only. The empirical figures below come from private research on XAUUSD H4 and **cannot be reproduced from this repository**; caveats are annotated on each figure. For example, the paired bar-vs-tick difference in the private audit was `-0.013R/trade` (95% time-cluster bootstrap CI `[-0.023, -0.004]`), small next to the `~+0.08R/trade` bot-vs-random gap in Fig. 3 (both use the same bar-based engine).

Research code for education. Nothing here is investment advice.

## Key Empirical Figures

### 1. Bar Backtest vs. Tick Simulation
![Bar vs Tick](figures/fig1_bar_vs_tick.png)

### 2. Stress-Test Funnel & V8 Holdout
![Stress-Test Funnel and Holdout](figures/fig2_funnel_and_holdout.png)

### 3. Random-Entry Baseline (BUY / SELL Split)
![Random-Entry Baseline](figures/fig3_random_baseline.png)

### 4. ML Meta-Labeling Null Result
![ML Null Result](figures/fig5_ml_null.png)

### Additional figures
- [Regime dependence by year](figures/fig4_regime_by_year.png) (development vs. descriptive-only validation)
- [Data QA: DST H4 grid drift, BTCUSD example](figures/fig6_data_qa.png)

## Project layout
```
quant_validation/   dsr.py, splits.py, random_baseline.py, bar_vs_tick_demo.py
tests/              pytest suite (run with `python -m pytest`)
docs/METHODOLOGY.md validation discipline and lessons learned
figures/            figures from private research (not reproducible here)
```

## References
- Bailey, D. H., & López de Prado, M. (2014). *The Deflated Sharpe Ratio: Correcting for Selection Bias, Backtest Overfitting, and Non-Normality*. Journal of Portfolio Management, 40(5), 94–107.
- López de Prado, M. (2018). *Advances in Financial Machine Learning*. Wiley.
- Joubert, J. F. (2022). *Meta-Labeling: Theory and Framework*. SSRN ID: [4032018](https://papers.ssrn.com/sol3/papers.cfm?abstract_id=4032018).

---
*Transparency note: The specification for this repository was authored by the project owner; the codebase was generated with LLM assistance and verified via diff review and unit tests.*
