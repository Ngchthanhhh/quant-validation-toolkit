"""Random-entry baseline with +-5% sequential trade-count calibration."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class RandomBaselineResult:
    """Summary of random-entry Monte Carlo simulations.

    ``sim_mean_*`` arrays contain ``NaN`` for simulations in which no trade of
    that side was taken; summarise them with ``np.nanmedian`` / ``np.nanpercentile``.
    """

    n_sims: int
    calibrated_m: int
    target_taken: int
    mean_taken: float
    rel_count_error: float
    sim_mean_r: np.ndarray
    sim_mean_buy_r: np.ndarray
    sim_mean_sell_r: np.ndarray


def simulate_sequential_trades(
    sig_indices: np.ndarray,
    directions: np.ndarray,
    bar_times: np.ndarray,
    exit_times_buy: np.ndarray,
    r_buy: np.ndarray,
    exit_times_sell: np.ndarray,
    r_sell: np.ndarray,
) -> tuple[int, float, float, int, float, int, float]:
    """Simulate 1-position-at-a-time sequential execution over precomputed labels.

    ``bar_times`` and ``exit_times_*`` must be integers expressed in the same
    unit (for example epoch seconds). Per-side means are ``NaN`` when no trade
    of that side was taken.
    """
    cur_exit = -10**18
    n_buy = 0
    sum_buy = 0.0
    n_sell = 0
    sum_sell = 0.0

    for pos in range(len(sig_indices)):
        idx = int(sig_indices[pos])
        if bar_times[idx] >= cur_exit:
            if directions[pos] == 1:
                cur_exit = int(exit_times_buy[idx])
                sum_buy += float(r_buy[idx])
                n_buy += 1
            else:
                cur_exit = int(exit_times_sell[idx])
                sum_sell += float(r_sell[idx])
                n_sell += 1

    n_tot = n_buy + n_sell
    sum_tot = sum_buy + sum_sell
    mean_tot = (sum_tot / n_tot) if n_tot > 0 else np.nan
    mean_buy = (sum_buy / n_buy) if n_buy > 0 else np.nan
    mean_sell = (sum_sell / n_sell) if n_sell > 0 else np.nan
    return n_tot, sum_tot, mean_tot, n_buy, mean_buy, n_sell, mean_sell


def _build_dir_vector(m_total: int, buy_ratio: float) -> np.ndarray:
    m_buy = int(round(m_total * buy_ratio))
    m_buy = max(0, min(m_total, m_buy))
    dirs = np.empty(m_total, dtype=np.int32)
    dirs[:m_buy] = 1
    dirs[m_buy:] = -1
    return dirs


def calibrate_signal_count(
    cand_indices: np.ndarray,
    target_taken: int,
    buy_ratio: float,
    bar_times: np.ndarray,
    exit_times_buy: np.ndarray,
    r_buy: np.ndarray,
    exit_times_sell: np.ndarray,
    r_sell: np.ndarray,
    tol: float = 0.05,
    n_calib_sims: int = 100,
    seed: int = 1042,
) -> int:
    """Binary-search signal count m so average taken trades match target within +-tol."""
    n_cand = len(cand_indices)
    if target_taken <= 0 or n_cand == 0:
        return 1

    rng = np.random.RandomState(seed)

    def eval_m(m_try: int) -> float:
        m_try = int(max(1, min(n_cand, m_try)))
        dirs_base = _build_dir_vector(m_try, buy_ratio)
        tot = 0.0
        for _ in range(n_calib_sims):
            picked = rng.choice(cand_indices, size=m_try, replace=False)
            picked.sort()
            d_sim = dirs_base.copy()
            rng.shuffle(d_sim)
            n_tk, *_ = simulate_sequential_trades(
                picked, d_sim, bar_times, exit_times_buy, r_buy, exit_times_sell, r_sell
            )
            tot += n_tk
        return tot / n_calib_sims

    lo = 1
    hi = n_cand
    best_m = int(min(n_cand, max(1, round(target_taken))))
    best_err = abs(eval_m(best_m) - target_taken) / max(1.0, float(target_taken))
    if best_err <= tol:
        return best_m

    for _ in range(18):
        if lo > hi:
            break
        mid = (lo + hi) // 2
        mean_tk = eval_m(mid)
        err = abs(mean_tk - target_taken) / max(1.0, float(target_taken))
        if err < best_err:
            best_err = err
            best_m = mid
        if err <= tol:
            return mid
        if mean_tk < target_taken:
            lo = mid + 1
        else:
            hi = mid - 1

    return best_m


def run_random_baseline(
    cand_indices: np.ndarray,
    target_taken: int,
    buy_ratio: float,
    bar_times: np.ndarray,
    exit_times_buy: np.ndarray,
    r_buy: np.ndarray,
    exit_times_sell: np.ndarray,
    r_sell: np.ndarray,
    n_sims: int = 200,
    tol: float = 0.05,
    seed: int = 42,
    calib_seed: int = 1042,
) -> RandomBaselineResult:
    """Calibrate m and run N random-entry sequential baseline simulations."""
    m = calibrate_signal_count(
        cand_indices=cand_indices,
        target_taken=target_taken,
        buy_ratio=buy_ratio,
        bar_times=bar_times,
        exit_times_buy=exit_times_buy,
        r_buy=r_buy,
        exit_times_sell=exit_times_sell,
        r_sell=r_sell,
        tol=tol,
        seed=calib_seed,
    )

    rng = np.random.RandomState(seed)
    dirs_base = _build_dir_vector(m, buy_ratio)
    taken_counts = np.zeros(n_sims, dtype=np.float64)
    mean_r_all = np.zeros(n_sims, dtype=np.float64)
    mean_r_buy = np.zeros(n_sims, dtype=np.float64)
    mean_r_sell = np.zeros(n_sims, dtype=np.float64)

    for i in range(n_sims):
        picked = rng.choice(cand_indices, size=m, replace=False)
        picked.sort()
        d_sim = dirs_base.copy()
        rng.shuffle(d_sim)
        n_tk, _, m_tot, _, m_b, _, m_s = simulate_sequential_trades(
            picked, d_sim, bar_times, exit_times_buy, r_buy, exit_times_sell, r_sell
        )
        taken_counts[i] = n_tk
        mean_r_all[i] = m_tot
        mean_r_buy[i] = m_b
        mean_r_sell[i] = m_s

    mean_taken = float(np.mean(taken_counts))
    rel_err = abs(mean_taken - target_taken) / max(1.0, float(target_taken))
    return RandomBaselineResult(
        n_sims=n_sims,
        calibrated_m=m,
        target_taken=target_taken,
        mean_taken=mean_taken,
        rel_count_error=rel_err,
        sim_mean_r=mean_r_all,
        sim_mean_buy_r=mean_r_buy,
        sim_mean_sell_r=mean_r_sell,
    )
