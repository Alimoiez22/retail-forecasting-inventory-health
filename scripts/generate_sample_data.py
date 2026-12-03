"""Generate reproducible synthetic Store x SKU daily retail sales and inventory data."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

CATEGORIES = ("Beverages", "Snacks", "Dairy", "Personal Care", "Household")
REGIONS = ("North", "Central", "South", "East", "West")
WEATHER_OPTIONS = ("Clear", "Cloudy", "Rainy", "Warm")


def generate_retail_dataset(
    n_stores: int = 5,
    n_skus: int = 20,
    n_days: int = 760,
    start_date: str = "2022-01-01",
    seed: int = 42,
) -> pd.DataFrame:
    """Create a deterministic Store x SKU daily dataset with seasonality, promotions, and stock dynamics."""
    rng = np.random.default_rng(seed)
    dates = pd.date_range(start=start_date, periods=n_days, freq="D")

    stores = [(f"S{i:03d}", REGIONS[(i - 1) % len(REGIONS)]) for i in range(1, n_stores + 1)]
    skus = [(f"P{j:04d}", CATEGORIES[(j - 1) % len(CATEGORIES)], 15.0 + (j % 7) * 6.5) for j in range(1, n_skus + 1)]

    day_idx = np.arange(n_days)
    dow = dates.dayofweek.to_numpy()
    weekend_boost = np.where(dow >= 5, 1.24, 1.0)
    annual_wave = 1.0 + 0.18 * np.sin(2.0 * np.pi * day_idx / 365.25)

    rows: list[pd.DataFrame] = []
    for s_idx, (store_id, region) in enumerate(stores):
        store_scale = 0.85 + 0.12 * s_idx
        for k_idx, (sku_id, category, base_price) in enumerate(skus):
            base_demand = 28.0 + (k_idx % 8) * 9.0 + (s_idx * 3.5)
            promo = (rng.random(n_days) < 0.14).astype(int)
            discount = np.where(promo == 1, rng.choice([10.0, 15.0, 20.0], size=n_days), 0.0)
            price = np.round(base_price * (1.0 + 0.04 * np.sin(2.0 * np.pi * day_idx / 180.0)), 2)

            weather = rng.choice(WEATHER_OPTIONS, size=n_days, p=[0.50, 0.25, 0.15, 0.10])
            weather_mult = np.where(weather == "Rainy", 0.90, np.where(weather == "Warm", 1.06, 1.0))

            expected_demand = (
                base_demand
                * store_scale
                * weekend_boost
                * annual_wave
                * weather_mult
                * np.where(promo == 1, 1.32, 1.0)
                * np.power(1.0 - discount / 100.0, -0.45)
            )
            units_sold = np.maximum(0, rng.poisson(np.maximum(expected_demand, 1.0))).astype(int)

            # Simulate realistic replenishment every 4 days or when stock falls below 3 days of cover
            inventory = np.zeros(n_days, dtype=float)
            ordered = np.zeros(n_days, dtype=float)
            stock = float(base_demand * 6.0)
            for t in range(n_days):
                sold = float(units_sold[t])
                stock = max(0.0, stock - sold)
                order_qty = 0.0
                if t % 4 == 0 or stock < base_demand * 2.5:
                    order_qty = round(base_demand * 5.0 + rng.normal(0.0, 5.0), 0)
                    order_qty = max(0.0, order_qty)
                    stock += order_qty
                inventory[t] = round(stock, 0)
                ordered[t] = order_qty

            seasonality = np.where(
                dates.month.isin([11, 12, 1]),
                "Winter",
                np.where(dates.month.isin([6, 7, 8]), "Summer", "Shoulder"),
            )

            rows.append(
                pd.DataFrame(
                    {
                        "date": dates.strftime("%Y-%m-%d"),
                        "store_id": store_id,
                        "sku_id": sku_id,
                        "category": category,
                        "region": region,
                        "inventory_level": inventory,
                        "units_sold": units_sold,
                        "units_ordered": ordered,
                        "price": price,
                        "discount": discount,
                        "promotion": promo,
                        "seasonality": seasonality,
                        "weather_condition": weather,
                    }
                )
            )

    return pd.concat(rows, ignore_index=True)


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate synthetic retail sales dataset.")
    parser.add_argument("--output", type=Path, default=Path("data/raw/sales_data.csv"))
    parser.add_argument("--stores", type=int, default=5)
    parser.add_argument("--skus", type=int, default=20)
    parser.add_argument("--days", type=int, default=760)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    df = generate_retail_dataset(n_stores=args.stores, n_skus=args.skus, n_days=args.days, seed=args.seed)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(args.output, index=False)
    print(f"Generated {len(df)} rows -> {args.output}")


if __name__ == "__main__":
    main()
