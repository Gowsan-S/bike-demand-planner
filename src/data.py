"""Dataset loading, continuous hourly grid alignment, and leakage-free feature engineering."""

from __future__ import annotations

import hashlib
import io
import zipfile
from datetime import datetime, timedelta
from pathlib import Path
from typing import Sequence

import numpy as np
import polars as pl
import requests

UCI_DATASET_URL = "https://archive.ics.uci.edu/static/public/275/bike+sharing+dataset.zip"
TEST_START_DATE = "2012-12-04"  # Last 28 days: 2012-12-04 .. 2012-12-31
VAL_FOLDS = [
    ("2012-10-09", "2012-11-05"),
    ("2012-11-06", "2012-12-03"),
]

# Strictly leakage-free operational features available at forecast origin (D-1 23:00):
# deterministic calendar + >=24h past demand lags + past-only observed weather (<= D-1 23:00).
BASIC_OPERATIONAL_FEATURES = [
    "hr",
    "weekday",
    "workingday",
    "holiday",
    "mnth",
    "season",
    "yr",
    "lag_24",
    "lag_168",
    "yest_temp",
    "yest_hum",
    "yest_ws",
]

OPERATIONAL_FEATURES = [
    "hr",
    "weekday",
    "workingday",
    "holiday",
    "mnth",
    "season",
    "yr",
    "lag_24",
    "lag_48",
    "lag_168",
    "lag_336",
    "same_hr_4wk_mean",
    "yest_mean_cnt",
    "prev7d_mean_cnt",
    "yest_temp",
    "yest_hum",
    "yest_ws",
    "yest_wind",
    "yest_23h_temp",
    "yest_23h_ws",
]

# Comparison-only synthetic 6h-block forecast scenario (not used as operational model input)
FORECAST_SCENARIO_FEATURES = [
    "hr",
    "weekday",
    "workingday",
    "holiday",
    "mnth",
    "season",
    "yr",
    "lag_24",
    "lag_48",
    "lag_168",
    "lag_336",
    "same_hr_4wk_mean",
    "yest_mean_cnt",
    "prev7d_mean_cnt",
    "temp_fcst",
    "hum_fcst",
    "wind_fcst",
    "ws_fcst",
    "yest_temp",
]

# Comparison-only leaky oracle upper bound (actual day-D hourly weather, never deployed)
ORACLE_WEATHER_FEATURES = [
    "hr",
    "weekday",
    "workingday",
    "holiday",
    "mnth",
    "season",
    "yr",
    "lag_24",
    "lag_48",
    "lag_168",
    "lag_336",
    "same_hr_4wk_mean",
    "yest_mean_cnt",
    "prev7d_mean_cnt",
    "temp_obs",
    "hum_obs",
    "wind_obs",
    "ws_obs",
    "yest_temp",
]


def ensure_dataset(data_dir: Path | str = "data") -> Path:
    """Download and extract the UCI Bike Sharing dataset if hour.csv is missing."""
    data_path = Path(data_dir)
    hour_csv = data_path / "hour.csv"
    if hour_csv.exists():
        return hour_csv
    data_path.mkdir(parents=True, exist_ok=True)
    resp = requests.get(UCI_DATASET_URL, timeout=60)
    resp.raise_for_status()
    with zipfile.ZipFile(io.BytesIO(resp.content)) as zf:
        zf.extractall(data_path)
    if not hour_csv.exists():
        raise FileNotFoundError(f"Expected {hour_csv} after downloading UCI dataset.")
    return hour_csv


def _simulate_forecast_scenario(df: pl.DataFrame) -> pl.DataFrame:
    """Construct a synthetic 6-hour-block weather forecast proxy strictly for comparison benchmarking.

    This is kept solely for ablation comparison against the operational past-only weather model
    and is never exposed to the deployed operational forecaster.
    """
    blocks = df.group_by(["dteday", "block6"], maintain_order=True).agg(
        [
            pl.col("temp_obs").mean().alias("temp_b"),
            pl.col("hum_obs").mean().alias("hum_b"),
            pl.col("wind_obs").mean().alias("wind_b"),
            pl.col("ws_obs").mean().alias("ws_b"),
        ]
    )
    t_fcst, h_fcst, w_fcst, ws_fcst = [], [], [], []
    for row in blocks.iter_rows(named=True):
        key = f"{row['dteday']}-b{row['block6']}".encode("utf-8")
        seed = int.from_bytes(hashlib.sha256(key).digest()[:8], "little")
        rng = np.random.default_rng(seed)
        t_fcst.append(float(np.clip(row["temp_b"] + rng.normal(0.0, 0.04), 0.0, 1.0)))
        h_fcst.append(float(np.clip(row["hum_b"] + rng.normal(0.0, 0.08), 0.0, 1.0)))
        w_fcst.append(float(np.clip(row["wind_b"] + rng.normal(0.0, 0.05), 0.0, 1.0)))
        ws_base = int(np.clip(round(row["ws_b"]), 1, 4))
        u = rng.random()
        step = -1 if u < 0.075 else (1 if u < 0.15 else 0)
        ws_fcst.append(float(np.clip(ws_base + step, 1, 3)))

    blocks = blocks.with_columns(
        [
            pl.Series("temp_fcst", t_fcst),
            pl.Series("hum_fcst", h_fcst),
            pl.Series("wind_fcst", w_fcst),
            pl.Series("ws_fcst", ws_fcst),
        ]
    )
    return df.join(
        blocks.select(["dteday", "block6", "temp_fcst", "hum_fcst", "wind_fcst", "ws_fcst"]),
        on=["dteday", "block6"],
        how="left",
    )


def load_prepared_data(data_dir: Path | str = "data") -> pl.DataFrame:
    """Load hour.csv onto a continuous 2011-2012 hourly grid with origin-aligned features."""
    hour_csv = ensure_dataset(data_dir)
    raw = pl.read_csv(hour_csv).with_columns(
        (pl.col("dteday").str.to_datetime("%Y-%m-%d") + pl.duration(hours=pl.col("hr"))).alias("dt")
    )

    grid_dts: list[datetime] = []
    cur = datetime(2011, 1, 1, 0)
    end_dt = datetime(2012, 12, 31, 23)
    while cur <= end_dt:
        grid_dts.append(cur)
        cur += timedelta(hours=1)

    df = pl.DataFrame({"dt": grid_dts}).join(raw, on="dt", how="left")

    day_hol = raw.group_by("dteday").agg(pl.col("holiday").max().alias("day_hol"))
    day_sea = raw.group_by("dteday").agg(pl.col("season").first().alias("day_sea"))

    df = df.with_columns(
        [
            pl.col("cnt").is_not_null().alias("was_observed"),
            pl.col("dt").dt.strftime("%Y-%m-%d").alias("dteday"),
            pl.col("dt").dt.hour().alias("hr"),
            (pl.col("dt").dt.year() - 2011).alias("yr"),
            pl.col("dt").dt.month().alias("mnth"),
            (pl.col("dt").dt.weekday() % 7).alias("weekday"),
            pl.col("cnt").fill_null(0.0).cast(pl.Float64).alias("cnt"),
        ]
    )
    df = df.join(day_hol, on="dteday", how="left").join(day_sea, on="dteday", how="left")
    df = df.with_columns(
        [
            pl.col("day_hol").fill_null(0).cast(pl.Int64).alias("holiday"),
            pl.col("day_sea").forward_fill().backward_fill().cast(pl.Int64).alias("season"),
        ]
    )
    df = df.with_columns(
        [
            pl.when((pl.col("weekday").is_in([1, 2, 3, 4, 5])) & (pl.col("holiday") == 0))
            .then(1)
            .otherwise(0)
            .alias("workingday"),
            pl.col("temp").forward_fill().backward_fill().alias("temp_obs"),
            pl.col("hum").forward_fill().backward_fill().alias("hum_obs"),
            pl.col("windspeed").forward_fill().backward_fill().alias("wind_obs"),
            pl.col("weathersit").forward_fill().backward_fill().alias("ws_obs"),
            (pl.col("hr") // 6).alias("block6"),
        ]
    )

    df = _simulate_forecast_scenario(df)

    # Strictly origin-aligned demand lags (all >= 24h prior, fully known at D-1 23:00)
    df = df.with_columns(
        [
            pl.col("cnt").shift(24).alias("lag_24"),
            pl.col("cnt").shift(48).alias("lag_48"),
            pl.col("cnt").shift(168).alias("lag_168"),
            pl.col("cnt").shift(336).alias("lag_336"),
            (
                (
                    pl.col("cnt").shift(168)
                    + pl.col("cnt").shift(336)
                    + pl.col("cnt").shift(504)
                    + pl.col("cnt").shift(672)
                )
                / 4.0
            ).alias("same_hr_4wk_mean"),
        ]
    )

    # Strictly past-only daily and origin-hour (D-1 23:00) summaries
    daily = (
        df.group_by("dteday", maintain_order=True)
        .agg(
            [
                pl.col("cnt").mean().alias("day_mean_cnt"),
                pl.col("temp_obs").mean().alias("day_temp"),
                pl.col("hum_obs").mean().alias("day_hum"),
                pl.col("wind_obs").mean().alias("day_wind"),
                pl.col("wind_obs").max().alias("day_max_wind"),
                pl.col("ws_obs").mean().alias("day_ws"),
                pl.col("ws_obs").max().alias("day_max_ws"),
            ]
        )
        .with_columns(
            [
                pl.col("day_mean_cnt").shift(1).alias("yest_mean_cnt"),
                pl.col("day_mean_cnt").shift(1).rolling_mean(7).alias("prev7d_mean_cnt"),
                pl.col("day_temp").shift(1).alias("yest_temp"),
                pl.col("day_hum").shift(1).alias("yest_hum"),
                pl.col("day_wind").shift(1).alias("yest_wind"),
                pl.col("day_max_wind").shift(1).alias("yest_max_wind"),
                pl.col("day_ws").shift(1).alias("yest_ws"),
                pl.col("day_max_ws").shift(1).alias("yest_max_ws"),
            ]
        )
    )
    last_hr = (
        df.filter(pl.col("hr") == 23)
        .sort("dteday")
        .select(["dteday", "temp_obs", "hum_obs", "wind_obs", "ws_obs"])
        .with_columns(
            [
                pl.col("temp_obs").shift(1).alias("yest_23h_temp"),
                pl.col("hum_obs").shift(1).alias("yest_23h_hum"),
                pl.col("wind_obs").shift(1).alias("yest_23h_wind"),
                pl.col("ws_obs").shift(1).alias("yest_23h_ws"),
            ]
        )
        .select(["dteday", "yest_23h_temp", "yest_23h_hum", "yest_23h_wind", "yest_23h_ws"])
    )

    df = df.join(
        daily.select(
            [
                "dteday",
                "yest_mean_cnt",
                "prev7d_mean_cnt",
                "yest_temp",
                "yest_hum",
                "yest_wind",
                "yest_max_wind",
                "yest_ws",
                "yest_max_ws",
            ]
        ),
        on="dteday",
        how="left",
    ).join(last_hr, on="dteday", how="left")
    return df


def compute_metrics(y_true: Sequence[float], y_pred: Sequence[float]) -> dict[str, float]:
    """Compute MAE and RMSE."""
    yt = np.asarray(y_true, dtype=np.float64)
    yp = np.asarray(y_pred, dtype=np.float64)
    return {
        "mae": float(np.mean(np.abs(yt - yp))),
        "rmse": float(np.sqrt(np.mean((yt - yp) ** 2))),
    }
