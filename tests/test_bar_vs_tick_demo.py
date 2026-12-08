import numpy as np
import pytest

from quant_validation.bar_vs_tick_demo import compare_bar_vs_tick_from_series, run_synthetic_bar_vs_tick_demo


@pytest.mark.parametrize("seed", [1, 7, 42, 99, 2026])
def test_synthetic_demo_exact_three_way_attribution_across_seeds(seed):
    res = run_synthetic_bar_vs_tick_demo(n_bars=1200, ticks_per_bar=30, seed=seed)
    assert res.n_trades > 10
    assert "SYNTHETIC" in res.disclaimer.upper()
    total_explained = res.force_close_bias_r + res.slippage_bias_r + res.intraday_order_bias_r
    assert total_explained == pytest.approx(res.tick_sum_r - res.bar_sum_r, abs=1e-9)
    # Stop fills at the first tick beyond the stop can only be worse than the bar engine's fill at the stop level.
    assert res.slippage_bias_r <= 0.0


def test_intraday_both_sl_and_tp_in_same_bar_attributed_cleanly():
    # Construct 25 bars (6 ticks/bar): entry at bar 10 close=100.0, r_unit=10.0, sl=1.0 (90), tp=1.5 (115).
    # On bar 11, tick hits TP=116 first, then drops to SL=88 inside the same bar.
    # Bar engine sees both lows[11]<=90 and highs[11]>=115 -> conservative SL-first (-1.0R).
    # Tick engine hits TP=116 first -> +1.5R.
    n_bars = 25
    ticks_2d = np.full((n_bars, 6), 100.0, dtype=np.float64)
    ticks_2d[11] = [102.0, 116.0, 110.0, 95.0, 88.0, 92.0]
    highs = ticks_2d.max(axis=1)
    lows = ticks_2d.min(axis=1)
    closes = ticks_2d[:, -1]

    res = compare_bar_vs_tick_from_series(
        ticks_2d=ticks_2d,
        highs=highs,
        lows=lows,
        closes=closes,
        hold_bars=10,
        sl_r=1.0,
        tp_r=1.5,
        r_unit=10.0,
        cost_usd=0.0,
    )
    assert res.n_trades == 1
    assert res.bar_sum_r == pytest.approx(-1.0, abs=1e-9)
    assert res.tick_sum_r == pytest.approx(1.5, abs=1e-9)
    assert res.force_close_bias_r == pytest.approx(0.0, abs=1e-9)
    assert res.slippage_bias_r == pytest.approx(0.0, abs=1e-9)
    assert res.intraday_order_bias_r == pytest.approx(2.5, abs=1e-9)


def _flat_series(n_bars=25, ticks=6):
    return np.full((n_bars, ticks), 100.0, dtype=np.float64)


def _compare(ticks_2d):
    return compare_bar_vs_tick_from_series(
        ticks_2d=ticks_2d,
        highs=ticks_2d.max(axis=1),
        lows=ticks_2d.min(axis=1),
        closes=ticks_2d[:, -1],
        hold_bars=10,
        sl_r=1.0,
        tp_r=1.5,
        r_unit=10.0,
        cost_usd=0.0,
    )


def test_force_bar_stop_hit_is_attributed_to_force_close_blind_spot():
    # Entry at bar 10 (close=100), force bar = 20. Bar engine force-closes at close[20]=100 (0R),
    # while the tick engine is stopped out inside bar 20 at 89 (-1.1R incl. slippage).
    t = _flat_series()
    t[20] = [100.0, 95.0, 89.0, 92.0, 98.0, 100.0]
    res = _compare(t)
    assert res.n_trades == 1
    assert res.bar_sum_r == pytest.approx(0.0, abs=1e-9)
    assert res.tick_sum_r == pytest.approx(-1.1, abs=1e-9)
    assert res.force_close_bias_r == pytest.approx(-1.1, abs=1e-9)
    assert res.slippage_bias_r == pytest.approx(0.0, abs=1e-9)
    assert res.intraday_order_bias_r == pytest.approx(0.0, abs=1e-9)


def test_same_exit_stop_slippage_is_isolated():
    # Both engines exit via SL in bar 11: bar fills at 90 (-1.0R), tick fills at first tick <= 90 (89 -> -1.1R).
    t = _flat_series()
    t[11] = [100.0, 95.0, 89.0, 88.0, 90.0, 91.0]
    res = _compare(t)
    assert res.bar_sum_r == pytest.approx(-1.0, abs=1e-9)
    assert res.tick_sum_r == pytest.approx(-1.1, abs=1e-9)
    assert res.slippage_bias_r == pytest.approx(-0.1, abs=1e-9)
    assert res.force_close_bias_r == pytest.approx(0.0, abs=1e-9)
    assert res.intraday_order_bias_r == pytest.approx(0.0, abs=1e-9)
