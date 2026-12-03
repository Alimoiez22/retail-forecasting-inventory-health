# Deployment & Power BI Integration Guide

## Local Python Run

```bash
python -m venv .venv
source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -r requirements.txt

# 1. Generate synthetic data (or place your own CSV at data/raw/sales_data.csv)
python scripts/generate_sample_data.py --output data/raw/sales_data.csv

# 2. Run ETL to create Star Schema tables in data/
python -m src.data.etl --input data/raw/sales_data.csv --output-dir data

# 3. Train XGBoost & log metrics to MLflow
python -m src.models.train --data-dir data --models-dir models

# 4. Serve FastAPI + interactive web dashboard
uvicorn src.api.main:app --host 127.0.0.1 --port 8000
```

## Docker Container

Build and run the pre-seeded API + dashboard image:

```bash
docker build -t retail-forecasting-inventory-health .
docker run --rm -p 8000:8000 retail-forecasting-inventory-health
```

Then visit `http://127.0.0.1:8000` (dashboard) or `http://127.0.0.1:8000/docs` (OpenAPI).

## Power BI Star Schema Setup

`src/data/etl.py` and `src/models/train.py` export a clean Star Schema into `data/`:

| Table | Role | Grain |
|---|---|---|
| `FactSales.csv` | Fact | Daily `date × store_id × sku_id` sales & revenue |
| `FactInventory.csv` | Fact | Daily `date × store_id × sku_id` stock cover, stockout risk, sell-through |
| `FactForecast.csv` | Fact | Chronological validation forecasts & 80% confidence bounds |
| `DimStore.csv` | Dimension | `store_id`, `region` |
| `DimSKU.csv` | Dimension | `sku_id`, `category` |
| `DimDate.csv` | Dimension | `date`, `year`, `month`, `month_name`, `day_of_week`, `day_name`, `is_weekend` |

In Power BI Desktop: **Get Data → Text/CSV**, load the 6 CSV files, and link `Fact*` foreign keys (`date`, `store_id`, `sku_id`) to `DimDate`, `DimStore`, and `DimSKU` with one-to-many single-direction relationships.
