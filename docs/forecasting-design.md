# Forecasting Design & Leakage Prevention

## Feature Contract (`src/models/features.py`)

Training and serving share the exact same feature definition (`FEATURE_COLUMNS`):

- **Pricing & promotion:** `price`, `discount`, `effective_price = price * (1 - discount / 100)`, `promotion`
- **Calendar & seasonality:** `day_of_week`, `is_weekend`, `month`, `day_of_year`, `week_of_year`, `sin_doy`, `cos_doy`
- **Strictly backward-looking lags:** `lag_1`, `lag_7`, `lag_14`, `lag_28`, `rolling_mean_7`, `rolling_std_7`, `rolling_mean_28` (computed on `units_sold.shift(1)` per `store_id × sku_id`)
- **Frozen categorical vocabularies:** `store_id`, `sku_id`, `category`, `region`, `seasonality`, `weather_condition` mapped to integer codes saved in `models/model_metadata.json` (`-1` for unseen values)

Automated tests in `tests/test_features.py` perturb future observations and assert that earlier feature rows remain bit-for-bit identical.

## Chronological Evaluation & Intervals

- `src/models/train.py` splits strictly by date (earliest 80% of dates for training, latest 20% out-of-time validation).
- Out-of-time residuals calibrate an empirical **80% confidence interval** (`interval_q80_by_series` per Store × SKU where >= 15 validation rows exist, falling back to `interval_q80_global`).
- During multi-day recursive inference (`src/models/predict.py`), each predicted day is appended to the series history before computing lags for step `t + 1`.
- If `models/xgb_model.json` is absent, inference degrades gracefully to `baseline_mean_28d`.
