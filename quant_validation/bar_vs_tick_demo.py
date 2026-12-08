"""Synthetic random-walk demo illustrating bar-vs-tick simulation divergence.

IMPORTANT DISCLAIMER:
    This module runs strictly on synthetic random-walk tick data aggregated into
    bars. It demonstrates three exact transition-matrix attribution components:
      1. Force-close blind spot: bar engine closes at ``close[force_bar]``
         ignoring SL/TP hits inside ``force_bar`` (``bar_exit == "force"`` and
         ``tick_exit != "force"``).
      2. Same-exit slippage: both engines exit via the same mechanism
         (``bar_exit == tick_exit``), differing by stop-tick slippage.
      3. Intraday order reversals: both SL and TP occur inside the same bar and
         the conservative SL-first bar rule disagrees with the tick sequence
         (``bar_exit != "force"`` and ``bar_exit != tick_exit``).
    On a driftless synthetic walk only the stop-slippage term is systematically
    negative. The force-close term averages roughly zero (its sign depends on the
    strategy's exit logic) and the intra-bar order term is rarely triggered with
    the default parameters. The point of the demo is the exact, reconciled
    attribution, not a claim about the size of real-world bias.
    It does NOT use real market data, real strategy logic, or claim to reproduce
    empirical production/research numbers.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class SyntheticDemoResult:
    """Comparison and exact 3-way attribution between synthetic bar and tick runs."""

    n_trades: int
    bar_sum_r: float
    tick_sum_r: float
    force_close_bias_r: float
    slippage_bias_r: float
    intraday_order_bias_r: float
    disclaimer: str


def generate_synthetic_ticks_and_bars(
    n_bars: int = 2000,
    ticks_per_bar: int = 40,
    step_sigma: float = 0.6,
    start_price: float = 2000.0,
    seed: int = 42,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Generate a synthetic random-walk tick series and aggregate into OHLC bars."""
    rng = np.random.RandomState(seed)
    total_ticks = n_bars * ticks_per_bar
    increments = rng.normal(loc=0.0, scale=step_sigma, size=total_ticks)
    prices = start_price + np.cumsum(increments)
    ticks_2d = prices.reshape(n_bars, ticks_per_bar)

    opens = ticks_2d[:, 0]
    highs = ticks_2d.max(axis=1)
    lows = ticks_2d.min(axis=1)
    closes = ticks_2d[:, -1]
    return ticks_2d, opens, highs, lows, closes


def compare_bar_vs_tick_from_series(
    ticks_2d: np.ndarray,
    highs: np.ndarray,
    lows: np.ndarray,
    closes: np.ndarray,
    hold_bars: int = 10,
    sl_r: float = 1.0,
    tp_r: float = 1.5,
    r_unit: float = 10.0,
    cost_usd: float = 0.20,
) -> SyntheticDemoResult:
    """Compare bar vs tick execution on a provided tick/OHLC array with exact attribution."""
    n_bars = len(closes)
    entry_bars = range(10, n_bars - hold_bars - 2, hold_bars + 2)

    bar_sum_r = 0.0
    tick_sum_r = 0.0
    force_close_bias_r = 0.0
    slippage_bias_r = 0.0
    intraday_order_bias_r = 0.0
    n_trades = 0

    for i in entry_bars:
        entry_price = float(closes[i])
        sl_price = entry_price - sl_r * r_unit
        tp_price = entry_price + tp_r * r_unit
        force_bar = i + hold_bars

        # 1) Bar simulation: checks j in (i+1 .. force_bar-1) with SL-first priority,
        #    and force-closes at close[force_bar] ignoring intra-bar SL/TP on force_bar.
        bar_exit = "force"
        bar_r = (float(closes[force_bar]) - entry_price - cost_usd) / r_unit
        for j in range(i + 1, force_bar):
            if lows[j] <= sl_price:
                bar_exit = "SL"
                bar_r = -sl_r - cost_usd / r_unit
                break
            if highs[j] >= tp_price:
                bar_exit = "TP"
                bar_r = tp_r - cost_usd / r_unit
                break

        # 2) Tick simulation: checks every tick up to and including force_bar;
        #    SL fills at the actual tick price (with slippage), TP fills at tp_price.
        tick_exit = "force"
        tick_r = (float(closes[force_bar]) - entry_price - cost_usd) / r_unit
        found = False
        for j in range(i + 1, force_bar + 1):
            for px in ticks_2d[j]:
                px_f = float(px)
                if px_f <= sl_price:
                    tick_exit = "SL"
                    tick_r = (px_f - entry_price - cost_usd) / r_unit
                    found = True
                    break
                if px_f >= tp_price:
                    tick_exit = "TP"
                    tick_r = tp_r - cost_usd / r_unit
                    found = True
                    break
            if found:
                break

        diff_r = tick_r - bar_r
        bar_sum_r += bar_r
        tick_sum_r += tick_r
        n_trades += 1

        # Exact partition of all (bar_exit -> tick_exit) pairs:
        if bar_exit == "force" and tick_exit != "force":
            force_close_bias_r += diff_r
        elif bar_exit == tick_exit:
            slippage_bias_r += diff_r
        else:
            intraday_order_bias_r += diff_r

    return SyntheticDemoResult(
        n_trades=n_trades,
        bar_sum_r=float(bar_sum_r),
        tick_sum_r=float(tick_sum_r),
        force_close_bias_r=float(force_close_bias_r),
        slippage_bias_r=float(slippage_bias_r),
        intraday_order_bias_r=float(intraday_order_bias_r),
        disclaimer="SYNTHETIC RANDOM-WALK DEMO ONLY — does not reproduce real strategy numbers.",
    )


def run_synthetic_bar_vs_tick_demo(
    n_bars: int = 2000,
    ticks_per_bar: int = 40,
    hold_bars: int = 10,
    sl_r: float = 1.0,
    tp_r: float = 1.5,
    r_unit: float = 10.0,
    cost_usd: float = 0.20,
    seed: int = 42,
) -> SyntheticDemoResult:
    """Run the synthetic random-walk bar-vs-tick demo with exact 3-way attribution."""
    ticks_2d, _, highs, lows, closes = generate_synthetic_ticks_and_bars(
        n_bars=n_bars,
        ticks_per_bar=ticks_per_bar,
        seed=seed,
    )
    return compare_bar_vs_tick_from_series(
        ticks_2d=ticks_2d,
        highs=highs,
        lows=lows,
        closes=closes,
        hold_bars=hold_bars,
        sl_r=sl_r,
        tp_r=tp_r,
        r_unit=r_unit,
        cost_usd=cost_usd,
    )


if __name__ == "__main__":
    res = run_synthetic_bar_vs_tick_demo()
    print(res.disclaimer)
    print(
        f"Trades={res.n_trades} | Bar SumR={res.bar_sum_r:+.2f}R | "
        f"Tick SumR={res.tick_sum_r:+.2f}R | "
        f"Force-close={res.force_close_bias_r:+.2f}R | "
        f"Same-exit slippage={res.slippage_bias_r:+.2f}R | "
        f"Intraday order={res.intraday_order_bias_r:+.2f}R"
    )
