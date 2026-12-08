"""Fixed-cutoff Dev / Validation / Holdout splitting and SHA-256 sealing."""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd


@dataclass(frozen=True)
class SplitMasks:
    """Boolean masks and boundary timestamps for fixed-ratio chronological splits."""

    dev_mask: np.ndarray
    val_mask: np.ndarray
    holdout_mask: np.ndarray
    purged_mask: np.ndarray
    ts_dev_end: pd.Timestamp
    ts_val_end: pd.Timestamp


def fixed_time_split(
    df: pd.DataFrame,
    time_col: str = "signal_time",
    exit_col: str | None = "exit_time",
    dev_ratio: float = 0.70,
    val_ratio: float = 0.85,
    purge_hours: float = 0.0,
) -> SplitMasks:
    """Split a time-ordered DataFrame into fixed Dev / Validation / Holdout segments.

    Rows whose ``exit_col`` crosses into the next segment (or fall inside the
    optional ``purge_hours`` buffer before a boundary) are marked in ``purged_mask``
    and excluded from the earlier segment to prevent label leakage.
    """
    if not (0.0 < dev_ratio < val_ratio < 1.0):
        raise ValueError("Require 0 < dev_ratio < val_ratio < 1")
    if time_col not in df.columns:
        raise KeyError(f"Missing time_col '{time_col}'")

    sig_t = pd.to_datetime(df[time_col])
    uniq_t = np.sort(sig_t.unique())
    if len(uniq_t) < 3:
        raise ValueError("Need at least 3 unique timestamps to form 3 splits")

    idx_dev = int(round(dev_ratio * (len(uniq_t) - 1)))
    idx_val = int(round(val_ratio * (len(uniq_t) - 1)))
    ts_dev_end = pd.Timestamp(uniq_t[idx_dev])
    ts_val_end = pd.Timestamp(uniq_t[idx_val])

    purge_delta = pd.Timedelta(hours=float(purge_hours))

    if exit_col is not None and exit_col in df.columns:
        ex_t = pd.to_datetime(df[exit_col])
        dev_mask = (sig_t < ts_dev_end) & (ex_t < (ts_dev_end - purge_delta))
        val_mask = (sig_t >= ts_dev_end) & (sig_t < ts_val_end) & (ex_t < (ts_val_end - purge_delta))
        holdout_mask = sig_t >= ts_val_end
        purged_mask = ~(dev_mask | val_mask | holdout_mask)
    else:
        dev_mask = sig_t < ts_dev_end
        val_mask = (sig_t >= ts_dev_end) & (sig_t < ts_val_end)
        holdout_mask = sig_t >= ts_val_end
        purged_mask = np.zeros(len(df), dtype=bool)

    return SplitMasks(
        dev_mask=np.asarray(dev_mask, dtype=bool),
        val_mask=np.asarray(val_mask, dtype=bool),
        holdout_mask=np.asarray(holdout_mask, dtype=bool),
        purged_mask=np.asarray(purged_mask, dtype=bool),
        ts_dev_end=ts_dev_end,
        ts_val_end=ts_val_end,
    )


def compute_file_sha256(path: str | Path) -> str:
    """Compute SHA-256 hex digest of a file using streaming reads."""
    p = Path(path)
    h = hashlib.sha256()
    with p.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def create_holdout_manifest(
    files: dict[str, str | Path],
    metadata: dict[str, Any] | None = None,
    output_path: str | Path | None = None,
) -> dict[str, Any]:
    """Create a SHA-256 sealing manifest for split datasets and holdout artifacts."""
    hashes = {name: compute_file_sha256(p) for name, p in files.items()}
    manifest: dict[str, Any] = {
        "files_sha256": hashes,
        "metadata": metadata or {},
    }
    if output_path is not None:
        out = Path(output_path)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8")
    return manifest


def verify_holdout_manifest(
    files: dict[str, str | Path],
    manifest: dict[str, Any] | str | Path,
) -> bool:
    """Verify that every file matches its sealed SHA-256 digest in the manifest."""
    if isinstance(manifest, (str, Path)):
        manifest_data = json.loads(Path(manifest).read_text(encoding="utf-8"))
    else:
        manifest_data = manifest

    expected = manifest_data.get("files_sha256", {})
    for name, p in files.items():
        if name not in expected:
            raise KeyError(f"File '{name}' missing from manifest")
        actual = compute_file_sha256(p)
        if actual != expected[name]:
            raise ValueError(
                f"SHA-256 mismatch for '{name}': expected {expected[name]}, got {actual}"
            )
    return True
