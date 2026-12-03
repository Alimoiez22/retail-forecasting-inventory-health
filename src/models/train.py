"""Train an XGBoost Store x SKU demand model on a chronological split with MLflow tracking."""

from __future__ import annotations

import argparse
import json
import os
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path

import mlflow
import numpy as np
import pandas as pd
import xgboost as xgb

from src.models.features import FEATURE_COLUMNS, prepare_features

DEFAULT_DATA_DIR = Path("data")
DEFAULT_MODELS_DIR = Path("models")
DEFAULT_EXPERIMENT = "retail-demand-forecasting"


@dataclass(frozen=True)
class Metrics:
    """Forecast evaluation metrics."""

    mae: float
    rmse: float
    mape: float
    wape: float


def compute_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> Metrics:
    """Compute MAE, RMSE, non-zero MAPE (%), and WAPE (%)."""
    y_t = np.asarray(y_true, dtype=float)
    y_p = np.maximum(np.asarray(y_pred, dtype=float), 0.0)
    err = y_t - y_p
    mae = float(np.mean(np.abs(err)))
    rmse = float(np.sqrt(np.mean(err**2)))
    nonzero = y_t > 0
    mape = float(np.mean(np.abs(err[nonzero]) / y_t[nonzero]) * 100.0) if np.any(nonzero) else 0.0
    denom = float(np.sum(np.abs(y_t)))
    wape = float(np.sum(np.abs(err)) / denom * 100.0) if denom > 0 else 0.0
    return Metrics(mae=round(mae, 4), rmse=round(rmse, 4), mape=round(mape, 2), wape=round(wape, 2))


def load_training_frame(data_dir: Path) -> pd.DataFrame:
    """Merge FactSales with store/SKU dimensions when present."""
    sales_path = data_dir / "FactSales.csv"
    if not sales_path.exists():
        raise FileNotFoundError(f"Missing {sales_path}. Run `python -m src.data.etl` first.")
    df = pd.read_csv(sales_path)
    dim_store = data_dir / "DimStore.csv"
    dim_sku = data_dir / "DimSKU.csv"
    if dim_store.exists():
        df = df.merge(pd.read_csv(dim_store), on="store_id", how="left")
    if dim_sku.exists():
        df = df.merge(pd.read_csv(dim_sku), on="sku_id", how="left")
    df["date"] = pd.to_datetime(df["date"])
    return df


def chronological_split(df: pd.DataFrame, val_fraction: float = 0.2) -> tuple[pd.DataFrame, pd.DataFrame, pd.Timestamp]:
    """Split feature frame strictly by date so validation never overlaps training."""
    unique_dates = np.sort(df["date"].unique())
    if len(unique_dates) < 5:
        raise ValueError("Need at least 5 distinct dates for a chronological train/validation split.")
    split_idx = max(1, min(len(unique_dates) - 1, int(len(unique_dates) * (1.0 - val_fraction))))
    cutoff_date = pd.Timestamp(unique_dates[split_idx])
    train_df = df[df["date"] < cutoff_date].copy()
    val_df = df[df["date"] >= cutoff_date].copy()
    return train_df, val_df, cutoff_date


def train_and_evaluate(
    data_dir: Path = DEFAULT_DATA_DIR,
    models_dir: Path = DEFAULT_MODELS_DIR,
    val_fraction: float = 0.2,
    tracking_uri: str | None = None,
) -> dict[str, object]:
    """Train XGBoost on chronological split, compare baselines, log to MLflow, and save artifacts."""
    raw_df = load_training_frame(data_dir)
    featured, category_mappings = prepare_features(raw_df, drop_incomplete_lags=True)
    if featured.empty:
        raise ValueError("Feature dataframe is empty after computing lag features (need >28 days per series).")

    train_df, val_df, cutoff_date = chronological_split(featured, val_fraction=val_fraction)
    x_train = train_df[list(FEATURE_COLUMNS)]
    y_train = train_df["units_sold"].to_numpy(dtype=float)
    x_val = val_df[list(FEATURE_COLUMNS)]
    y_val = val_df["units_sold"].to_numpy(dtype=float)

    params = {
        "n_estimators": 250,
        "max_depth": 6,
        "learning_rate": 0.05,
        "subsample": 0.85,
        "colsample_bytree": 0.85,
        "min_child_weight": 5,
        "random_state": 42,
        "n_jobs": -1,
    }
    model = xgb.XGBRegressor(**params)
    model.fit(x_train, y_train, eval_set=[(x_val, y_val)], verbose=False)

    val_pred = np.maximum(model.predict(x_val), 0.0)
    xgb_metrics = compute_metrics(y_val, val_pred)

    baseline_metrics = {
        "naive_lag1": asdict(compute_metrics(y_val, val_df["lag_1"].to_numpy(dtype=float))),
        "seasonal_naive_lag7": asdict(compute_metrics(y_val, val_df["lag_7"].to_numpy(dtype=float))),
        "rolling_mean_28d": asdict(compute_metrics(y_val, val_df["rolling_mean_28"].to_numpy(dtype=float))),
    }

    abs_residuals = np.abs(y_val - val_pred)
    global_q80 = float(np.quantile(abs_residuals, 0.80))
    val_with_err = val_df[["store_id", "sku_id"]].copy()
    val_with_err["abs_err"] = abs_residuals
    series_q80: dict[str, float] = {}
    for (store_id, sku_id), grp in val_with_err.groupby(["store_id", "sku_id"]):
        if len(grp) >= 15:
            series_q80[f"{store_id}::{sku_id}"] = round(float(np.quantile(grp["abs_err"], 0.80)), 2)

    default_uri = f"sqlite:///{(Path.cwd() / 'mlflow.db').as_posix()}"
    resolved_uri = tracking_uri or os.environ.get("MLFLOW_TRACKING_URI") or default_uri
    mlflow.set_tracking_uri(resolved_uri)
    mlflow.set_experiment(DEFAULT_EXPERIMENT)
    with mlflow.start_run(run_name=f"xgb-chronological-{cutoff_date.strftime('%Y-%m-%d')}") as run:
        mlflow.log_params(params)
        mlflow.log_param("split_cutoff_date", cutoff_date.strftime("%Y-%m-%d"))
        mlflow.log_param("train_rows", len(train_df))
        mlflow.log_param("val_rows", len(val_df))
        mlflow.log_metrics(
            {
                "val_mae": xgb_metrics.mae,
                "val_rmse": xgb_metrics.rmse,
                "val_mape": xgb_metrics.mape,
                "val_wape": xgb_metrics.wape,
                "baseline_naive_mape": baseline_metrics["naive_lag1"]["mape"],
                "baseline_seasonal_mape": baseline_metrics["seasonal_naive_lag7"]["mape"],
                "baseline_mean28_mape": baseline_metrics["rolling_mean_28d"]["mape"],
                "interval_q80_halfwidth": round(global_q80, 2),
            }
        )
        run_id = run.info.run_id

    models_dir.mkdir(parents=True, exist_ok=True)
    model_path = models_dir / "xgb_model.json"
    model.save_model(model_path)

    metadata = {
        "trained_at_utc": datetime.now(timezone.utc).isoformat(),
        "mlflow_run_id": run_id,
        "split_cutoff_date": cutoff_date.strftime("%Y-%m-%d"),
        "train_rows": int(len(train_df)),
        "val_rows": int(len(val_df)),
        "feature_columns": list(FEATURE_COLUMNS),
        "category_mappings": category_mappings,
        "interval_q80_global": round(global_q80, 2),
        "interval_q80_by_series": series_q80,
        "metrics": {
            "xgboost": asdict(xgb_metrics),
            **baseline_metrics,
        },
    }
    metadata_path = models_dir / "model_metadata.json"
    metadata_path.write_text(json.dumps(metadata, indent=2), encoding="utf-8")

    # Export out-of-time predictions to FactForecast.csv for Power BI consumption
    fact_forecast = val_df[["date", "store_id", "sku_id", "units_sold"]].copy()
    fact_forecast["date"] = fact_forecast["date"].dt.strftime("%Y-%m-%d")
    fact_forecast["predicted_demand"] = np.round(val_pred, 2)
    half_widths = np.array(
        [
            series_q80.get(f"{s}::{k}", global_q80)
            for s, k in zip(fact_forecast["store_id"], fact_forecast["sku_id"], strict=True)
        ]
    )
    fact_forecast["confidence_lower"] = np.round(np.maximum(val_pred - half_widths, 0.0), 2)
    fact_forecast["confidence_upper"] = np.round(val_pred + half_widths, 2)
    fact_forecast["model_name"] = "xgboost"
    fact_forecast.to_csv(data_dir / "FactForecast.csv", index=False)

    return metadata


def main() -> None:
    parser = argparse.ArgumentParser(description="Train XGBoost retail forecasting model with MLflow tracking.")
    parser.add_argument("--data-dir", type=Path, default=DEFAULT_DATA_DIR)
    parser.add_argument("--models-dir", type=Path, default=DEFAULT_MODELS_DIR)
    parser.add_argument("--val-fraction", type=float, default=0.2)
    parser.add_argument("--tracking-uri", type=str, default=None)
    args = parser.parse_args()

    metadata = train_and_evaluate(
        data_dir=args.data_dir,
        models_dir=args.models_dir,
        val_fraction=args.val_fraction,
        tracking_uri=args.tracking_uri,
    )
    print(f"Training complete (MLflow run {metadata['mlflow_run_id']}):")
    print(json.dumps(metadata["metrics"], indent=2))


if __name__ == "__main__":
    main()
