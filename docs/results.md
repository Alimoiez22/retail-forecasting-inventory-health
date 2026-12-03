# Evaluation Results

Benchmark executed via `python scripts/evaluate_baselines.py` on the reproducible 76,000-row synthetic Store × SKU dataset (`5 stores × 20 SKUs × 760 days`, 2022-01-01 to 2024-01-30) using a strict chronological 80/20 date split.

## Chronological Validation Metrics

| Model / Baseline | MAE | RMSE | MAPE (%) | WAPE (%) |
|---|---:|---:|---:|---:|
| **XGBoost** | **6.90** | **8.89** | **11.28%** | **9.81%** |
| 28-Day Rolling Mean | 11.79 | 16.54 | 17.42% | 16.76% |
| Seasonal Naive (Lag 7) | 14.32 | 19.95 | 21.51% | 20.36% |
| Naive (Lag 1) | 15.94 | 22.07 | 23.82% | 22.66% |

Machine-readable metrics are saved in [results_metrics.json](results_metrics.json).

![Forecast comparison](images/forecast_comparison.png)
![Inventory KPIs and validation trace](images/inventory_kpis.png)
