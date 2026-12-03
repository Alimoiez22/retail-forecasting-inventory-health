"""Recursive multi-day Store x SKU demand forecasting with empirical 80% intervals and baseline fallback."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
import xgboost as xgb

from src.models.features import FEATURE_COLUMNS, add_calendar_features, encode_categoricals


@dataclass
class ForecastArtifacts:
    """Loaded model artifacts (or None when falling back to 28-day baseline)."""

    model: xgb.XGBRegressor | None
    metadata: dict[str, object]


def load_artifacts(models_dir: Path) -> ForecastArtifacts:
    """Load trained XGBoost model and metadata if present."""
    model_path = models_dir / "xgb_model.json"
    meta_path = models_dir / "model_metadata.json"
    if not model_path.exists() or not meta_path.exists():
        return ForecastArtifacts(model=None, metadata={})

    model = xgb.XGBRegressor()
    model.load_model(model_path)
    metadata = json.loads(meta_path.read_text(encoding="utf-8"))
    return ForecastArtifacts(model=model, metadata=metadata)


def forecast_series(
    sales_df: pd.DataFrame,
    store_id: str,
    sku_id: str,
    horizon: int = 7,
    promotion: int = 0,
    artifacts: ForecastArtifacts | None = None,
) -> dict[str, object]:
    """Produce daily demand forecasts for `horizon` days after the series' last observed date."""
    if horizon < 1 or horizon > 365:
        raise ValueError("horizon must be between 1 and 365.")

    series = sales_df[(sales_df["store_id"] == store_id) & (sales_df["sku_id"] == sku_id)].copy()
    if series.empty:
        raise KeyError(f"Unknown store/SKU pair: store_id={store_id!r}, sku_id={sku_id!r}")

    series["date"] = pd.to_datetime(series["date"])
    series = series.sort_values("date").reset_index(drop=True)

    history_demand = series["units_sold"].astype(float).tolist()
    recent = series.tail(28)
    avg_price = float(recent["price"].mean())
    avg_discount = float(recent["discount"].mean())
    promo_flag = 1 if int(promotion) > 0 else 0

    last_row = series.iloc[-1]
    category = str(last_row.get("category", "General"))
    region = str(last_row.get("region", "Central"))
    seasonality = str(last_row.get("seasonality", "Regular"))
    weather = str(last_row.get("weather_condition", "Clear"))
    last_date = pd.Timestamp(last_row["date"])

    use_model = artifacts is not None and artifacts.model is not None
    model_name = "xgboost" if use_model else "baseline_mean_28d"

    if use_model:
        assert artifacts is not None and artifacts.model is not None
        meta = artifacts.metadata
        mappings = meta.get("category_mappings", {})
        by_series = meta.get("interval_q80_by_series", {})
        global_hw = float(meta.get("interval_q80_global", 15.0))
        half_width = float(by_series.get(f"{store_id}::{sku_id}", global_hw))
    else:
        recent_vals = np.asarray(history_demand[-28:], dtype=float)
        half_width = float(np.std(recent_vals) * 1.28) if len(recent_vals) > 1 else 10.0

    forecasts: list[dict[str, object]] = []
    for step in range(1, horizon + 1):
        target_date = last_date + pd.Timedelta(days=step)
        if use_model:
            assert artifacts is not None and artifacts.model is not None
            lag_1 = history_demand[-1]
            lag_7 = history_demand[-7] if len(history_demand) >= 7 else float(np.mean(history_demand[-7:]))
            lag_14 = history_demand[-14] if len(history_demand) >= 14 else float(np.mean(history_demand[-14:]))
            lag_28 = history_demand[-28] if len(history_demand) >= 28 else float(np.mean(history_demand[-28:]))
            rolling_7 = float(np.mean(history_demand[-7:]))
            rolling_std_7 = float(np.std(history_demand[-7:], ddof=1)) if len(history_demand[-7:]) >= 2 else 0.0
            rolling_28 = float(np.mean(history_demand[-28:]))

            row = pd.DataFrame(
                [
                    {
                        "date": target_date,
                        "store_id": store_id,
                        "sku_id": sku_id,
                        "category": category,
                        "region": region,
                        "seasonality": seasonality,
                        "weather_condition": weather,
                        "price": avg_price,
                        "discount": avg_discount,
                        "effective_price": avg_price * (1.0 - avg_discount / 100.0),
                        "promotion": promo_flag,
                        "lag_1": lag_1,
                        "lag_7": lag_7,
                        "lag_14": lag_14,
                        "lag_28": lag_28,
                        "rolling_mean_7": rolling_7,
                        "rolling_std_7": rolling_std_7,
                        "rolling_mean_28": rolling_28,
                    }
                ]
            )
            row = add_calendar_features(row)
            row = encode_categoricals(row, mappings)
            pred = float(max(0.0, artifacts.model.predict(row[list(FEATURE_COLUMNS)])[0]))
        else:
            pred = float(max(0.0, np.mean(history_demand[-28:])))
            if promo_flag:
                pred *= 1.15

        history_demand.append(pred)
        lower = max(0.0, pred - half_width)
        upper = pred + half_width
        forecasts.append(
            {
                "date": target_date.strftime("%Y-%m-%d"),
                "predicted_demand": round(pred, 2),
                "confidence_lower": round(lower, 2),
                "confidence_upper": round(upper, 2),
            }
        )

    return {
        "store_id": store_id,
        "sku_id": sku_id,
        "horizon": horizon,
        "promotion": promo_flag,
        "model": model_name,
        "forecasts": forecasts,
    }
