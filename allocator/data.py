from __future__ import annotations

from pathlib import Path

import pandas as pd

RESERVES: tuple[str, ...] = ("USDC", "PYUSD", "USDG", "CASH", "USDS", "USD1")
REQUIRED_COLUMNS = {"timestamp", "reserve", "supply_apr"}


def load_hourly_apr(path: str | Path) -> pd.DataFrame:
    """Load the provided hourly APR parquet as a timestamp x reserve matrix."""
    df = pd.read_parquet(path)
    missing_columns = REQUIRED_COLUMNS.difference(df.columns)
    if missing_columns:
        missing = ", ".join(sorted(missing_columns))
        raise ValueError(f"APR data is missing required columns: {missing}")

    df = df.loc[:, ["timestamp", "reserve", "supply_apr"]].copy()
    df["timestamp"] = pd.to_datetime(df["timestamp"], utc=True)
    df["reserve"] = df["reserve"].astype(str)
    df["supply_apr"] = pd.to_numeric(df["supply_apr"], errors="coerce")

    if df[["timestamp", "reserve", "supply_apr"]].isna().any().any():
        raise ValueError("APR data contains null timestamps, reserves, or APR values")

    unknown_reserves = sorted(set(df["reserve"]) - set(RESERVES))
    if unknown_reserves:
        raise ValueError(f"APR data contains unknown reserves: {unknown_reserves}")

    duplicated = df.duplicated(["timestamp", "reserve"])
    if duplicated.any():
        raise ValueError("APR data contains duplicate timestamp/reserve rows")

    wide = (
        df.pivot(index="timestamp", columns="reserve", values="supply_apr")
        .sort_index()
        .reindex(columns=RESERVES)
    )

    if wide.isna().any().any():
        raise ValueError("APR data must contain all six reserves at every timestamp")

    if not wide.index.is_monotonic_increasing:
        raise ValueError("APR timestamps must be sorted in increasing order")

    if len(wide.index) > 1:
        expected_step = pd.Timedelta(hours=1)
        observed_steps = wide.index.to_series().diff().dropna()
        if not observed_steps.eq(expected_step).all():
            raise ValueError("APR data must be hourly without gaps")

    return wide
