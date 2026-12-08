import pandas as pd
import pytest

from quant_validation.splits import create_holdout_manifest, fixed_time_split, verify_holdout_manifest


def test_fixed_time_split_with_purge():
    times = pd.date_range("2020-01-01", periods=100, freq="4h")
    exits = times + pd.Timedelta(hours=12)
    df = pd.DataFrame({"signal_time": times, "exit_time": exits})

    masks = fixed_time_split(df, dev_ratio=0.70, val_ratio=0.85, purge_hours=4.0)
    assert masks.dev_mask.sum() > 0
    assert masks.val_mask.sum() > 0
    assert masks.holdout_mask.sum() > 0
    assert masks.purged_mask.sum() > 0
    # No overlap across masks
    overlap = (
        (masks.dev_mask & masks.val_mask).any()
        or (masks.dev_mask & masks.holdout_mask).any()
        or (masks.val_mask & masks.holdout_mask).any()
    )
    assert not overlap
    # Dev exit times strictly respect boundary - purge
    assert (df.loc[masks.dev_mask, "exit_time"] < masks.ts_dev_end - pd.Timedelta(hours=4)).all()


def test_holdout_manifest_seal_and_tamper_detection(tmp_path):
    f1 = tmp_path / "dev_val.txt"
    f2 = tmp_path / "holdout.txt"
    f1.write_text("dev_val_data", encoding="utf-8")
    f2.write_text("holdout_data", encoding="utf-8")

    manifest_path = tmp_path / "MANIFEST.json"
    create_holdout_manifest({"dev": f1, "holdout": f2}, output_path=manifest_path)
    assert verify_holdout_manifest({"dev": f1, "holdout": f2}, manifest_path)

    f2.write_text("tampered", encoding="utf-8")
    with pytest.raises(ValueError, match="SHA-256 mismatch"):
        verify_holdout_manifest({"dev": f1, "holdout": f2}, manifest_path)
