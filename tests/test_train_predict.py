"""Tests for chronological training, MLflow logging, prediction determinism, and baseline fallback."""

from pathlib import Path

import pytest

from scripts.generate_sample_data import generate_retail_dataset
from src.data.etl import run_etl
from src.models.predict import ForecastArtifacts, forecast_series, load_artifacts
from src.models.train import load_training_frame, train_and_evaluate


@pytest.fixture()
def trained_env(tmp_path: Path) -> tuple[Path, Path]:
    raw_csv = tmp_path / "raw.csv"
    data_dir = tmp_path / "data"
    models_dir = tmp_path / "models"
    mlflow_db = tmp_path / "mlflow.db"

    df = generate_retail_dataset(n_stores=2, n_skus=2, n_days=90, seed=7)
    df.to_csv(raw_csv, index=False)
    run_etl(raw_path=raw_csv, output_dir=data_dir)
    train_and_evaluate(
        data_dir=data_dir,
        models_dir=models_dir,
        val_fraction=0.2,
        tracking_uri=f"sqlite:///{mlflow_db.as_posix()}",
    )
    return data_dir, models_dir


def test_training_outputs_artifacts_and_fact_forecast(trained_env: tuple[Path, Path]) -> None:
    data_dir, models_dir = trained_env
    assert (models_dir / "xgb_model.json").exists()
    assert (models_dir / "model_metadata.json").exists()
    assert (data_dir / "FactForecast.csv").exists()


def test_forecast_is_deterministic_and_intervals_ordered(trained_env: tuple[Path, Path]) -> None:
    data_dir, models_dir = trained_env
    sales_df = load_training_frame(data_dir)
    artifacts = load_artifacts(models_dir)

    res1 = forecast_series(sales_df, store_id="S001", sku_id="P0001", horizon=7, promotion=0, artifacts=artifacts)
    res2 = forecast_series(sales_df, store_id="S001", sku_id="P0001", horizon=7, promotion=0, artifacts=artifacts)
    assert res1 == res2
    assert res1["model"] == "xgboost"
    assert len(res1["forecasts"]) == 7

    for step in res1["forecasts"]:
        assert 0.0 <= step["confidence_lower"] <= step["predicted_demand"] <= step["confidence_upper"]


def test_baseline_fallback_and_promo_uplift(trained_env: tuple[Path, Path]) -> None:
    data_dir, _ = trained_env
    sales_df = load_training_frame(data_dir)
    empty_artifacts = ForecastArtifacts(model=None, metadata={})

    base = forecast_series(
        sales_df, store_id="S001", sku_id="P0001", horizon=3, promotion=0, artifacts=empty_artifacts
    )
    promo = forecast_series(
        sales_df, store_id="S001", sku_id="P0001", horizon=3, promotion=1, artifacts=empty_artifacts
    )
    assert base["model"] == "baseline_mean_28d"
    assert promo["forecasts"][0]["predicted_demand"] > base["forecasts"][0]["predicted_demand"]


def test_forecast_rejects_unknown_series_and_invalid_horizon(trained_env: tuple[Path, Path]) -> None:
    data_dir, models_dir = trained_env
    sales_df = load_training_frame(data_dir)
    artifacts = load_artifacts(models_dir)

    with pytest.raises(KeyError):
        forecast_series(sales_df, store_id="S999", sku_id="P9999", horizon=5, artifacts=artifacts)
    with pytest.raises(ValueError):
        forecast_series(sales_df, store_id="S001", sku_id="P0001", horizon=0, artifacts=artifacts)
