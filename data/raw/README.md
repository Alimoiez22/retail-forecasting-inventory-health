# Raw Input Data Schema

Place your raw Store × SKU daily retail dataset at `data/raw/sales_data.csv`, or generate a reproducible synthetic dataset with:

```bash
python scripts/generate_sample_data.py --output data/raw/sales_data.csv
```

## Required columns

| Column | Type | Description |
|---|---|---|
| `date` | ISO date (`YYYY-MM-DD`) | Observation date |
| `store_id` | string | Store identifier (e.g. `S001`) |
| `sku_id` | string | Product/SKU identifier (e.g. `P0001`) |
| `inventory_level` | float/int | End-of-day on-hand units |
| `units_sold` | float/int | Daily units sold (forecast target) |
| `price` | float | Unit list price |
| `discount` | float | Discount percentage (`0` to `100`) |
| `promotion` | int (`0`/`1`) | Active promotion indicator |

## Optional columns (filled with defaults if omitted)

- `category`, `region`, `units_ordered`, `seasonality`, `weather_condition`
