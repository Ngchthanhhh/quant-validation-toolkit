# quant-validation-toolkit

[![Tests](https://github.com/Ngchthanhhh/quant-validation-toolkit/actions/workflows/tests.yml/badge.svg)](https://github.com/Ngchthanhhh/quant-validation-toolkit/actions/workflows/tests.yml)

Statistical validation, leakage-safe splitting, random-entry baseline calibration, and synthetic bar-vs-tick divergence demos for systematic trading research.

## Goals
- **Quantify** backtest overfitting and selection bias using **Deflated Sharpe Ratio (DSR)** with explicit trial-count (`N`) accounting.
- Enforce chronological **Dev / Validation / Holdout** splits with purge buffers and **SHA-256 holdout sealing**.
- Benchmark directional strategies against **trade-count-calibrated (`±5%`) random-entry baselines** split by `BUY` / `SELL`.
- Decompose bar-vs-tick simulation differences **exactly** (force-close blind spot, same-exit stop slippage, intra-bar order reversals) on synthetic random-walk data. On a driftless walk only stop slippage is systematically negative; the force-close term averages ~0 and its sign depends on the exit logic.

## Quickstart

```bash
pip install -r requirements.txt
pip install -e .
python -m pytest -v
python -m quant_validation.bar_vs_tick_demo
```

## Python API Usage

```python
import numpy as np
import pandas as pd
from quant_validation import (
    compute_deflated_sharpe_ratio,
    create_holdout_manifest,
    fixed_time_split,
    run_random_baseline,
)

# 1. Deflated Sharpe Ratio with explicit total trial count (N)
trade_r = np.array([1.2, -1.0, 0.8, 1.5, -1.0, 0.4, 2.1, -1.0, 0.9, 1.1])
dsr_res = compute_deflated_sharpe_ratio(trade_r, n_trials=12)
print(f"SR={dsr_res.sharpe:.3f} | SR0={dsr_res.sr0:.3f} | DSR={dsr_res.dsr:.3f}")

# 2. Leakage-safe chronological split (purges trades crossing segment cutoffs)
df = pd.DataFrame({
    "signal_time": pd.date_range("2020-01-01", periods=100, freq="4h"),
    "exit_time": pd.date_range("2020-01-01 12:00", periods=100, freq="4h"),
})
splits = fixed_time_split(df, dev_ratio=0.70, val_ratio=0.85, purge_hours=4.0)

# 3. Trade-count-calibrated (±5%) random-entry baseline split by BUY / SELL
n_bars = 500
bar_times = np.arange(n_bars, dtype=np.int64) * 14400
baseline = run_random_baseline(
    cand_indices=np.arange(n_bars - 10),
    target_taken=40,
    buy_ratio=0.5,
    bar_times=bar_times,
    exit_times_buy=bar_times + 3 * 14400,
    r_buy=np.where(np.arange(n_bars) % 2 == 0, 1.0, -1.0),
    exit_times_sell=bar_times + 3 * 14400,
    r_sell=np.where(np.arange(n_bars) % 2 == 1, 1.0, -1.0),
    n_sims=100,
)
print(f"Baseline median R={np.nanmedian(baseline.sim_mean_r):.4f} (err={baseline.rel_count_error:.1%})")
```

See [`docs/METHODOLOGY.md`](docs/METHODOLOGY.md) for pre-registration discipline, effective sample size (`30 bots = 12 signal sets`), the meta-labeling null lesson, and engineering bugs caught during validation.

> **Scope.** The code in this repository runs on synthetic data only. The empirical figures below come from private research on XAUUSD H4 and **cannot be reproduced from this repository**; caveats are annotated on each figure. In that private audit:
> - Paired bar-vs-tick difference: **`-0.013R/trade`** (95% time-cluster bootstrap CI `[-0.023, -0.004]`), small relative to the bot-vs-random gap.
> - Bot-vs-random baseline gap: **`~+0.08R/trade`** in Fig. 3 (both evaluated on the same bar-based engine).
>
> See also: [`mql5-python-parity-harness`](https://github.com/Ngchthanhhh/mql5-python-parity-harness) (MQL5 parity harness).

Research code for education. Nothing here is investment advice.

## Key Empirical Figures

### 1. Bar Backtest vs. Tick Simulation
![Bar vs Tick](figures/fig1_bar_vs_tick.png)
*Empirical result from private XAUUSD H4 research; not reproducible from this repository.*

### 2. Stress-Test Funnel & V8 Holdout
![Stress-Test Funnel and Holdout](figures/fig2_funnel_and_holdout.png)
*Empirical result from private XAUUSD H4 research; not reproducible from this repository.*

### 3. Random-Entry Baseline (BUY / SELL Split)
![Random-Entry Baseline](figures/fig3_random_baseline.png)
*Empirical result from private XAUUSD H4 research; not reproducible from this repository.*

### 4. ML Meta-Labeling Null Result
![ML Null Result](figures/fig5_ml_null.png)
*Empirical result from private XAUUSD H4 research; not reproducible from this repository.*

### Additional figures
- [Regime dependence by year](figures/fig4_regime_by_year.png) (development vs. descriptive-only validation; illustrative, private data)
- [Data QA: DST H4 grid drift, BTCUSD example](figures/fig6_data_qa.png) (illustrative, private data)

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