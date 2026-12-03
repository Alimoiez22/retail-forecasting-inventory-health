"""Shared feature engineering pipeline for training and serving without target leakage."""

from __future__ import annotations

import numpy as np
import pandas as pd

CATEGORICAL_COLUMNS: tuple[str, ...] = (
    "store_id",
    "sku_id",
    "category",
    "region",
    "seasonality",
    "weather_condition",
)

NUMERIC_FEATURE_COLUMNS: tuple[str, ...] = (
    "price",
    "discount",
    "effective_price",
    "promotion",
    "day_of_week",
    "is_weekend",
    "month",
    "day_of_year",
    "week_of_year",
    "sin_doy",
    "cos_doy",
    "lag_1",
    "lag_7",
    "lag_14",
    "lag_28",
    "rolling_mean_7",
    "rolling_std_7",
    "rolling_mean_28",
)

FEATURE_COLUMNS: tuple[str, ...] = NUMERIC_FEATURE_COLUMNS + tuple(f"{c}_code" for c in CATEGORICAL_COLUMNS)


def build_category_mappings(df: pd.DataFrame) -> dict[str, dict[str, int]]:
    """Create deterministic string-to-integer mappings for categorical columns."""
    mappings: dict[str, dict[str, int]] = {}
    for col in CATEGORICAL_COLUMNS:
        if col in df.columns:
            values = sorted(df[col].astype(str).unique())
        else:
            values = ["Unknown"]
        mappings[col] = {val: idx for idx, val in enumerate(values)}
    return mappings


def add_calendar_features(df: pd.DataFrame) -> pd.DataFrame:
    """Add deterministic calendar and cyclical seasonality features from `date`."""
    out = df.copy()
    dates = pd.to_datetime(out["date"])
    out["day_of_week"] = dates.dt.dayofweek.astype(int)
    out["is_weekend"] = (out["day_of_week"] >= 5).astype(int)
    out["month"] = dates.dt.month.astype(int)
    out["day_of_year"] = dates.dt.dayofyear.astype(int)
    out["week_of_year"] = dates.dt.isocalendar().week.astype(int)
    angle = 2.0 * np.pi * out["day_of_year"] / 365.25
    out["sin_doy"] = np.sin(angle)
    out["cos_doy"] = np.cos(angle)
    return out


def add_lag_features(df: pd.DataFrame) -> pd.DataFrame:
    """Compute strictly backward-looking lag and rolling demand features per Store x SKU."""
    out = df.sort_values(["store_id", "sku_id", "date"]).copy()
    grouped = out.groupby(["store_id", "sku_id"], sort=False)["units_sold"]

    for lag in (1, 7, 14, 28):
        out[f"lag_{lag}"] = grouped.shift(lag)

    shifted = grouped.shift(1)
    out["rolling_mean_7"] = shifted.groupby([out["store_id"], out["sku_id"]], sort=False).transform(
        lambda s: s.rolling(window=7, min_periods=1).mean()
    )
    out["rolling_std_7"] = (
        shifted.groupby([out["store_id"], out["sku_id"]], sort=False)
        .transform(lambda s: s.rolling(window=7, min_periods=2).std())
        .fillna(0.0)
    )
    out["rolling_mean_28"] = shifted.groupby([out["store_id"], out["sku_id"]], sort=False).transform(
        lambda s: s.rolling(window=28, min_periods=1).mean()
    )
    return out


def encode_categoricals(df: pd.DataFrame, mappings: dict[str, dict[str, int]]) -> pd.DataFrame:
    """Encode categorical columns using frozen training vocabulary (-1 for unseen categories)."""
    out = df.copy()
    for col in CATEGORICAL_COLUMNS:
        mapping = mappings.get(col, {})
        series = out[col].astype(str) if col in out.columns else pd.Series("Unknown", index=out.index)
        out[f"{col}_code"] = series.map(mapping).fillna(-1).astype(int)
    return out


def prepare_features(
    df: pd.DataFrame,
    category_mappings: dict[str, dict[str, int]] | None = None,
    drop_incomplete_lags: bool = True,
) -> tuple[pd.DataFrame, dict[str, dict[str, int]]]:
    """Build the full feature frame shared across training and inference."""
    work = df.copy()
    defaults = (
        ("category", "General"),
        ("region", "Central"),
        ("seasonality", "Regular"),
        ("weather_condition", "Clear"),
    )
    for col, default in defaults:
        if col not in work.columns:
            work[col] = default

    work["effective_price"] = work["price"].astype(float) * (1.0 - work["discount"].astype(float) / 100.0)
    work = add_calendar_features(work)
    work = add_lag_features(work)

    mappings = category_mappings if category_mappings is not None else build_category_mappings(work)
    work = encode_categoricals(work, mappings)

    if drop_incomplete_lags:
        work = work.dropna(subset=["lag_1", "lag_7", "lag_14", "lag_28", "rolling_mean_7", "rolling_mean_28"])
        work = work.reset_index(drop=True)

    return work, mappings
