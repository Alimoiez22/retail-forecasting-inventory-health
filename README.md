# Retail Sales Forecasting & Inventory Health

[![CI](https://github.com/Alimoiez22/retail-forecasting-inventory-health/actions/workflows/ci.yml/badge.svg)](https://github.com/Alimoiez22/retail-forecasting-inventory-health/actions/workflows/ci.yml)
![Python](https://img.shields.io/badge/python-3.12%20%7C%203.13-blue)
![License](https://img.shields.io/badge/license-MIT-green)

An end-to-end data engineering and demand-forecasting pipeline for **Store × SKU** retail analytics: schema-validated ETL → inventory health KPIs → Star Schema export (`FactSales`, `FactInventory`, `FactForecast`, `DimStore`, `DimSKU`, `DimDate`) → chronological XGBoost forecasting tracked in MLflow → FastAPI service with an interactive web dashboard.

Final Year Project (COSC-4301), BSc Computer Science (Artificial Intelligence), The Islamia University of Bahawalpur (2022–2026).

| | |
|---|---|
| **Author** | Ali Moiez |
| **Supervisor** | Dr. Omer Ajmal |
| **Institution** | The Islamia University of Bahawalpur (IUB), Department of Computer Science |

## Architecture

```mermaid
flowchart LR
    RAW[("data/raw/sales_data.csv")] --> ETL["ETL & KPIs<br/>src/data/etl.py"]
    ETL --> FS[("FactSales.csv")]
    ETL --> FI[("FactInventory.csv<br/>stock cover, stockout risk,<br/>sell-through")]
    ETL --> DIMS[("DimStore / DimSKU / DimDate")]
    FS --> TRAIN["Chronological Training<br/>src/models/train.py<br/>XGBoost + Baselines"]
    TRAIN --> MLF[("MLflow<br/>params + metrics")]
    TRAIN --> MODEL[("models/xgb_model.json<br/>+ model_metadata.json")]
    TRAIN --> FF[("FactForecast.csv")]
    FS --> API["FastAPI<br/>src/api/main.py"]
    FI --> API
    MODEL --> API
    API --> UI["Interactive Dashboard<br/>src/api/static/index.html"]
    FS --> PBI["Power BI Star Schema"]
    FI --> PBI
    FF --> PBI
    DIMS --> PBI
```

## What It Does

| Stage | Description | Code |
|---|---|---|
| Ingest & validate | Enforces required schema, deduplicates `(date, store_id, sku_id)`, normalizes numeric bounds | `src/data/etl.py` |
| Inventory KPIs | Computes **Stock Cover (days)**, **Stockout Risk** (`< 3.0` days or zero stock), and **Sell-Through Rate** | `src/data/etl.py` |
| Star Schema export | Writes Power BI-ready `FactSales`, `FactInventory`, `DimStore`, `DimSKU`, `DimDate` CSVs | `src/data/etl.py` |
| Leakage-free features | Backward-looking lags (`1, 7, 14, 28`), rolling stats, cyclical calendar & pricing features | `src/models/features.py` |
| Chronological training | Splits strictly by date, evaluates against 3 baselines, calibrates 80% intervals, logs to MLflow | `src/models/train.py` |
| Recursive serving | Multi-day Store × SKU forecasts with promotion what-if toggle and 28-day baseline fallback | `src/models/predict.py` |
| API & dashboard | FastAPI REST service + interactive SVG dashboard + OpenAPI docs + Dockerfile | `src/api/` |

## Chronological Benchmark Results

Evaluated on a 76,000-row synthetic retail dataset (`5 stores × 20 SKUs × 760 days`, 2022-01-01 to 2024-01-30) using a strict chronological 80/20 date split (`python scripts/evaluate_baselines.py`).

| Model / Baseline | MAE | RMSE | MAPE (%) | WAPE (%) |
|---|---:|---:|---:|---:|
| **XGBoost** | **6.90** | **8.89** | **11.28%** | **9.81%** |
| 28-Day Rolling Mean | 11.79 | 16.54 | 17.42% | 16.76% |
| Seasonal Naive (Lag 7) | 14.32 | 19.95 | 21.51% | 20.36% |
| Naive (Lag 1) | 15.94 | 22.07 | 23.82% | 22.66% |

![Forecast comparison](docs/images/forecast_comparison.png)
![Inventory KPIs and validation trace](docs/images/inventory_kpis.png)

## Quick Start

Requires Python 3.12 or 3.13.

```bash
git clone https://github.com/Alimoiez22/retail-forecasting-inventory-health.git
cd retail-forecasting-inventory-health
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements-dev.txt
```

Run the full reproducible pipeline (generates synthetic data, builds Star Schema tables, trains XGBoost with MLflow tracking, generates evaluation plots, and starts the dashboard):

```bash
python scripts/generate_sample_data.py --output data/raw/sales_data.csv
python -m src.data.etl --input data/raw/sales_data.csv --output-dir data
python scripts/evaluate_baselines.py --data-dir data --models-dir models --docs-dir docs
uvicorn src.api.main:app --reload
```

Or run the fast CI fixture demo (`make demo`) or Docker container (`docker build -t retail-forecasting-inventory-health . && docker run -p 8000:8000 retail-forecasting-inventory-health`).

Open `http://127.0.0.1:8000` for the web dashboard or `http://127.0.0.1:8000/docs` for OpenAPI docs.

## API Endpoints

| Method | Path | Description |
|---|---|---|
| `GET` | `/` | Interactive Store × SKU demand & inventory dashboard |
| `GET` | `/health` | Readiness and model artifact status |
| `GET` | `/api/catalog` | Available `store_id` and `sku_id` lists |
| `GET` | `/api/sales?store_id=&sku_id=&limit=30` | Latest sales history rows |
| `GET` | `/api/inventory?store_id=&sku_id=` | Latest inventory KPI snapshot per Store × SKU |
| `GET` | `/api/forecast?store_id=&sku_id=&horizon=7&promotion=0` | Recursive daily forecast (1–365 days) with 80% empirical bounds and promo what-if toggle |

## Testing & Code Quality

```bash
ruff check .
pytest --cov=src --cov-report=term-missing
```

- **14 automated tests** across `tests/test_etl.py`, `tests/test_features.py`, `tests/test_train_predict.py`, and `tests/test_api.py` covering schema validation, KPI formulas, strict no-target-leakage guarantees, deterministic forecasting, baseline fallback, and API contracts (**92% statement coverage** across `src/`).
- GitHub Actions runs `ruff`, `pytest --cov`, and an end-to-end fixture pipeline check on Python 3.12 and 3.13 (`.github/workflows/ci.yml`).

## Repository Layout

```text
.
├── .github/workflows/ci.yml
├── data/
│   ├── fixtures/sample_sales_data.csv   # Compact CI & demo fixture (720 rows)
│   └── raw/README.md                    # Raw input schema contract
├── docs/
│   ├── deployment.md                    # Local, Docker, and Power BI star-schema guide
│   ├── forecasting-design.md            # Feature contract & leakage prevention
│   ├── results.md                       # Chronological benchmark report
│   ├── results_metrics.json             # Machine-readable evaluation metrics
│   ├── srs-traceability.md              # Requirements implementation matrix
│   └── images/                          # Benchmark & KPI charts
├── scripts/
│   ├── evaluate_baselines.py            # Benchmark & plot generator
│   └── generate_sample_data.py          # Deterministic Store × SKU data generator
├── src/
│   ├── data/etl.py                      # Cleaning, KPIs, and Star Schema export
│   ├── models/features.py               # Shared leakage-free feature engineering
│   ├── models/train.py                  # Chronological XGBoost training + MLflow
│   ├── models/predict.py                # Recursive forecasting + baseline fallback
│   └── api/                             # FastAPI service & interactive dashboard
├── tests/                               # Unit, leakage, training, and API tests
├── Dockerfile
├── Makefile
├── pyproject.toml
├── requirements.txt
└── requirements-dev.txt
```

## License

Released under the [MIT License](LICENSE).
