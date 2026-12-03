# Requirements Traceability & Implementation Status

| Area | Requirement | Status | Implementation |
|---|---|---|---|
| Data Ingestion | Validate raw retail CSV, clean nulls/outliers, deduplicate | Implemented | `src/data/etl.py` |
| Inventory KPIs | Stock cover (days), stockout risk (<3d), sell-through rate | Implemented | `src/data/etl.py` |
| Star Schema | Export FactSales, FactInventory, FactForecast + DimStore, DimSKU, DimDate | Implemented | `src/data/etl.py`, `src/models/train.py` |
| Leakage-Free Features | Backward-looking lags, rolling stats, calendar & pricing features | Implemented | `src/models/features.py` |
| Forecasting & Tracking | Chronological XGBoost, baseline comparisons, MLflow logging | Implemented | `src/models/train.py`, `scripts/evaluate_baselines.py` |
| Serving & UI | FastAPI REST endpoints + interactive web dashboard + Docker | Implemented | `src/api/main.py`, `src/api/static/index.html`, `Dockerfile` |
| Quality & CI | Automated lint (`ruff`), unit/API tests (`pytest --cov`), GitHub Actions | Implemented | `tests/`, `.github/workflows/ci.yml` |
| Scope Left Out | API authentication / RBAC and Power BI `.pbix` binary | Out of scope | Documented as future production hardening |
