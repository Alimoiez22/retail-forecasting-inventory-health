"""Tests for feature engineering and strict no-target-leakage guarantees."""

import pandas as pd
import pytest

from src.models.features import FEATURE_COLUMNS, prepare_features


def _build_series(days: int = 40) -> pd.DataFrame:
    dates = pd.date_range("2024-01-01", periods=days, freq="D")
    return pd.DataFrame(
        {
            "date": dates,
            "store_id": "S001",
            "sku_id": "P0001",
            "category": "Beverages",
            "region": "North",
            "units_sold": list(range(10, 10 + days)),
            "price": 20.0,
            "discount": 5.0,
            "promotion": 0,
            "seasonality": "Regular",
            "weather_condition": "Clear",
        }
    )


def test_prepare_features_produces_expected_columns_and_drops_warmup() -> None:
    df = _build_series(40)
    featured, mappings = prepare_features(df, drop_incomplete_lags=True)
    # 40 days minus 28-day warmup = 12 rows
    assert len(featured) == 12
    for col in FEATURE_COLUMNS:
        assert col in featured.columns
    assert mappings["store_id"]["S001"] == 0


def test_lag_features_do_not_leak_future_observations() -> None:
    df_a = _build_series(40)
    df_b = df_a.copy()
    # Perturb the last 3 future observations
    df_b.loc[37:, "units_sold"] = 9999

    feat_a, _ = prepare_features(df_a, drop_incomplete_lags=True)
    feat_b, _ = prepare_features(df_b, drop_incomplete_lags=True)

    # All rows strictly before index 37 in the original series (first 9 rows after 28-day warmup) must be identical
    cols = [c for c in FEATURE_COLUMNS]
    pd.testing.assert_frame_equal(feat_a.iloc[:9][cols], feat_b.iloc[:9][cols])


def test_effective_price_calculation() -> None:
    df = _build_series(35)
    df["price"] = 100.0
    df["discount"] = 20.0
    featured, _ = prepare_features(df, drop_incomplete_lags=True)
    assert featured["effective_price"].iloc[0] == pytest.approx(80.0)
