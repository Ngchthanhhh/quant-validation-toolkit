"""Deflated Sharpe Ratio (DSR) implementation with explicit trial-count discipline.

References:
    Bailey, D. H., & Lopez de Prado, M. (2014). The Deflated Sharpe Ratio:
    Correcting for Selection Bias, Backtest Overfitting, and Non-Normality.
    Journal of Portfolio Management, 40(5), 94-107.
    Lopez de Prado, M. (2018). Advances in Financial Machine Learning, Ch. 14.

The Undercounting-N Trap:
    DSR depends critically on ``n_trials`` (N), the total number of strategy
    configurations, parameter combinations, feature sets, and model variants
    evaluated across the full search space before selecting a candidate. A
    common failure mode in quantitative research is passing only the number of
    *surviving* or *final* candidates (for example, N=6) instead of the full
    trial space explored during development. Understating N pushes the null
    benchmark ``sr0`` downward and creates false statistical significance.
    Always log every trial in an append-only ledger and pass the full N
    explicitly.

Note on ``sr_std``:
    For real multi-trial evaluation, ``sr_std`` should be the empirical
    standard deviation of Sharpe ratios across the N trials. When ``sr_std`` is
    omitted (``None``), ``expected_max_sharpe`` falls back to the single-series
    asymptotic scaling ``1 / sqrt(n_obs)``, which ignores cross-trial Sharpe
    dispersion.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Sequence

import numpy as np
from scipy.stats import norm

EULER_MASCHERONI = 0.5772156649015329


@dataclass(frozen=True)
class DSRResult:
    """Container for Deflated Sharpe Ratio diagnostics."""

    sharpe: float
    sr0: float
    dsr: float
    n_obs: int
    n_trials: int
    skewness: float
    kurtosis: float


def expected_max_sharpe(n_trials: int, n_obs: int, sr_std: float | None = None) -> float:
    """Compute the expected maximum Sharpe ratio under the null across N trials.

    Uses the closed-form expression from Bailey & Lopez de Prado (2014)
    (false-strategy theorem; an approximation to the expected maximum of N
    independent standard normals):
        sr0_z = (1 - gamma) * norm.ppf(1 - 1 / N) + gamma * norm.ppf(1 - 1 / (N * e))

    Args:
        n_trials: Total number of trials tested (N >= 1). Must reflect the full
            search space, not just surviving candidates.
        n_obs: Number of return/trade observations (T >= 1).
        sr_std: Standard deviation of Sharpe estimates across the N trials.
            In real multi-trial studies, pass the empirical cross-trial std;
            when None, falls back to single-series scaling 1 / sqrt(n_obs).

    Returns:
        Expected maximum Sharpe benchmark ``sr0`` under the null hypothesis.
    """
    if n_trials < 1:
        raise ValueError(f"n_trials must be >= 1, got {n_trials}")
    if n_obs < 1:
        raise ValueError(f"n_obs must be >= 1, got {n_obs}")

    if n_trials == 1:
        return 0.0

    sr0_z = (1.0 - EULER_MASCHERONI) * float(norm.ppf(1.0 - 1.0 / n_trials)) + (
        EULER_MASCHERONI * float(norm.ppf(1.0 - 1.0 / (n_trials * math.e)))
    )
    scale = (1.0 / math.sqrt(n_obs)) if sr_std is None else float(sr_std)
    return float(sr0_z * scale)


def compute_deflated_sharpe_ratio(
    returns: Sequence[float] | np.ndarray,
    n_trials: int,
    sr_std: float | None = None,
) -> DSRResult:
    """Compute per-observation Sharpe Ratio and Deflated Sharpe Ratio (DSR).

    Adjusts the observed Sharpe ratio for non-normality (skewness and kurtosis)
    and multiple testing across ``n_trials`` trials.

    Args:
        returns: Sequence of per-trade or per-period returns (finite numbers).
        n_trials: Explicit total number of trials N (>= 1).
        sr_std: Cross-trial Sharpe standard deviation. For real multi-trial
            evaluation, pass the empirical std across trials; defaults to
            1 / sqrt(n_obs) when None.

    Returns:
        DSRResult with ``sharpe``, ``sr0``, ``dsr``, ``n_obs``, ``n_trials``,
        ``skewness``, and ``kurtosis`` (non-excess, i.e., normal = 3.0).
    """
    if n_trials < 1:
        raise ValueError(f"n_trials must be >= 1, got {n_trials}")

    arr = np.asarray(returns, dtype=np.float64)
    if arr.ndim != 1:
        raise ValueError("returns must be a 1D sequence")
    if len(arr) < 2:
        raise ValueError(f"returns must contain at least 2 observations, got {len(arr)}")
    if not np.all(np.isfinite(arr)):
        raise ValueError("returns must not contain NaN or Inf values")

    n_obs = len(arr)
    mu = float(np.mean(arr))
    sd = float(np.std(arr, ddof=1))
    if sd <= 1e-12:
        return DSRResult(
            sharpe=0.0,
            sr0=expected_max_sharpe(n_trials, n_obs, sr_std=sr_std),
            dsr=0.5 if mu == 0.0 else (1.0 if mu > 0.0 else 0.0),
            n_obs=n_obs,
            n_trials=n_trials,
            skewness=0.0,
            kurtosis=3.0,
        )

    sr = mu / sd
    z = (arr - mu) / sd
    skew = float(np.mean(z ** 3))
    kurt = float(np.mean(z ** 4))

    sr0 = expected_max_sharpe(n_trials, n_obs, sr_std=sr_std)
    denom_sq = max(1e-12, 1.0 - skew * sr + ((kurt - 1.0) / 4.0) * (sr ** 2))
    z_dsr = ((sr - sr0) * math.sqrt(n_obs - 1)) / math.sqrt(denom_sq)
    dsr = float(norm.cdf(z_dsr))

    return DSRResult(
        sharpe=sr,
        sr0=sr0,
        dsr=dsr,
        n_obs=n_obs,
        n_trials=n_trials,
        skewness=skew,
        kurtosis=kurt,
    )
