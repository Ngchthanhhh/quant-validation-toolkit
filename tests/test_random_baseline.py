import numpy as np

from quant_validation.random_baseline import run_random_baseline, simulate_sequential_trades


def test_simulate_sequential_trades_respects_non_overlap():
    bar_times = np.arange(0, 100 * 4, 4, dtype=np.int64)
    exit_buy = bar_times + 12  # holds for 3 bars
    exit_sell = bar_times + 12
    r_buy = np.ones(100)
    r_sell = -np.ones(100)

    sig_indices = np.array([0, 1, 2, 3, 10], dtype=np.int32)
    dirs = np.array([1, 1, 1, -1, -1], dtype=np.int32)
    n_tot, sum_tot, _, n_buy, _, n_sell, _ = simulate_sequential_trades(
        sig_indices, dirs, bar_times, exit_buy, r_buy, exit_sell, r_sell
    )
    # Bar 0 exits at t=12 (bar 3), so bars 1 and 2 are skipped; bar 3 and 10 are taken.
    assert n_tot == 3
    assert n_buy == 1
    assert n_sell == 2
    assert sum_tot == -1.0


def test_random_baseline_calibrates_within_5_percent():
    n_bars = 1000
    bar_times = np.arange(0, n_bars * 4, 4, dtype=np.int64)
    exit_buy = bar_times + 24
    exit_sell = bar_times + 24
    rng = np.random.RandomState(7)
    r_buy = rng.choice([-1.0, 2.0], size=n_bars, p=[0.65, 0.35])
    r_sell = rng.choice([-1.0, 2.0], size=n_bars, p=[0.65, 0.35])
    cand = np.arange(n_bars, dtype=np.int32)

    res = run_random_baseline(
        cand_indices=cand,
        target_taken=100,
        buy_ratio=0.55,
        bar_times=bar_times,
        exit_times_buy=exit_buy,
        r_buy=r_buy,
        exit_times_sell=exit_sell,
        r_sell=r_sell,
        n_sims=80,
        tol=0.05,
    )
    assert res.rel_count_error <= 0.05
    assert len(res.sim_mean_r) == 80


def test_one_sided_signals_yield_nan_for_missing_side():
    n_bars = 400
    bar_times = np.arange(0, n_bars * 4, 4, dtype=np.int64)
    exit_buy = bar_times + 8
    exit_sell = bar_times + 8
    r_buy = np.ones(n_bars)
    r_sell = -np.ones(n_bars)
    cand = np.arange(n_bars, dtype=np.int32)

    res = run_random_baseline(
        cand_indices=cand,
        target_taken=40,
        buy_ratio=1.0,  # BUY only: SELL means must be NaN, BUY means finite
        bar_times=bar_times,
        exit_times_buy=exit_buy,
        r_buy=r_buy,
        exit_times_sell=exit_sell,
        r_sell=r_sell,
        n_sims=20,
    )
    assert np.isnan(res.sim_mean_sell_r).all()
    assert np.isfinite(res.sim_mean_buy_r).all()
