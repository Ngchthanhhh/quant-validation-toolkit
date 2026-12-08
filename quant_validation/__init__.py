"""Quant Validation Toolkit."""

from .dsr import compute_deflated_sharpe_ratio, expected_max_sharpe
from .splits import compute_file_sha256, create_holdout_manifest, fixed_time_split, verify_holdout_manifest
from .random_baseline import calibrate_signal_count, run_random_baseline, simulate_sequential_trades

__all__ = [
    "compute_deflated_sharpe_ratio",
    "expected_max_sharpe",
    "compute_file_sha256",
    "create_holdout_manifest",
    "fixed_time_split",
    "verify_holdout_manifest",
    "calibrate_signal_count",
    "run_random_baseline",
    "simulate_sequential_trades",
    "run_synthetic_bar_vs_tick_demo",
]


def __getattr__(name: str):
    # Lazy import keeps `python -m quant_validation.bar_vs_tick_demo` free of runpy warnings.
    if name == "run_synthetic_bar_vs_tick_demo":
        from .bar_vs_tick_demo import run_synthetic_bar_vs_tick_demo

        return run_synthetic_bar_vs_tick_demo
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
