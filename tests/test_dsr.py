import math

import numpy as np
import pytest

from quant_validation.dsr import compute_deflated_sharpe_ratio, expected_max_sharpe


def test_expected_max_sharpe_monotonic_in_n():
    sr0_1 = expected_max_sharpe(1, 200)
    sr0_10 = expected_max_sharpe(10, 200)
    sr0_100 = expected_max_sharpe(100, 200)
    assert sr0_1 == 0.0
    assert sr0_10 < sr0_100


def test_expected_max_sharpe_matches_bailey_lopez_de_prado_closed_form():
    # With n_obs=1 (scale=1.0), compare against the norm.ppf closed form
    assert expected_max_sharpe(2, n_obs=1) == pytest.approx(0.51975, abs=1e-3)
    assert expected_max_sharpe(10, n_obs=1) == pytest.approx(1.5748, abs=1e-3)
    assert expected_max_sharpe(100, n_obs=1) == pytest.approx(2.5310, abs=1e-3)


def test_dsr_decreases_when_n_trials_increases():
    rng = np.random.RandomState(42)
    returns = rng.normal(loc=0.08, scale=1.0, size=300)
    res_low_n = compute_deflated_sharpe_ratio(returns, n_trials=2)
    res_high_n = compute_deflated_sharpe_ratio(returns, n_trials=500)
    assert res_low_n.sharpe == pytest.approx(res_high_n.sharpe)
    assert res_low_n.dsr > res_high_n.dsr


def test_dsr_invalid_inputs():
    with pytest.raises(ValueError):
        compute_deflated_sharpe_ratio([0.1, 0.2, 0.3], n_trials=0)
    with pytest.raises(ValueError):
        compute_deflated_sharpe_ratio([0.1], n_trials=5)
    with pytest.raises(ValueError):
        compute_deflated_sharpe_ratio([0.1, np.nan, 0.2], n_trials=5)
