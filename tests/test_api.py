"""API contract tests for FastAPI endpoints and dashboard."""

import pytest
from fastapi.testclient import TestClient

from scripts.generate_sample_data import generate_retail_dataset
from src.api.main import create_app
from src.data.etl import run_etl
from src.models.train import train_and_evaluate


@pytest.fixture(scope="module")
def client(tmp_path_factory: pytest.TempPathFactory) -> TestClient:
    tmp_path = tmp_path_factory.mktemp("api_env")
    raw_csv = tmp_path / "raw.csv"
    data_dir = tmp_path / "data"
    models_dir = tmp_path / "models"
    mlflow_db = tmp_path / "mlflow.db"

    generate_retail_dataset(n_stores=2, n_skus=2, n_days=65, seed=11).to_csv(raw_csv, index=False)
    run_etl(raw_path=raw_csv, output_dir=data_dir)
    train_and_evaluate(
        data_dir=data_dir,
        models_dir=models_dir,
        val_fraction=0.2,
        tracking_uri=f"sqlite:///{mlflow_db.as_posix()}",
    )
    app = create_app(data_dir=data_dir, models_dir=models_dir)
    return TestClient(app)


def test_health_and_dashboard(client: TestClient) -> None:
    r = client.get("/health")
    assert r.status_code == 200
    body = r.json()
    assert body["status"] == "ok"
    assert body["model_loaded"] is True

    dash = client.get("/")
    assert dash.status_code == 200
    assert "Retail Sales Forecasting" in dash.text


def test_catalog_sales_and_inventory_endpoints(client: TestClient) -> None:
    cat = client.get("/api/catalog")
    assert cat.status_code == 200
    assert "S001" in cat.json()["stores"]

    sales = client.get("/api/sales", params={"store_id": "S001", "sku_id": "P0001"})
    assert sales.status_code == 200
    assert sales.json()["count"] <= 30

    inv = client.get("/api/inventory", params={"store_id": "S001", "sku_id": "P0001"})
    assert inv.status_code == 200
    assert inv.json()["count"] == 1
    assert "stock_cover_days" in inv.json()["records"][0]


def test_forecast_endpoint_and_404_handling(client: TestClient) -> None:
    fc = client.get(
        "/api/forecast",
        params={"store_id": "S001", "sku_id": "P0001", "horizon": 5, "promotion": 1},
    )
    assert fc.status_code == 200
    payload = fc.json()
    assert payload["model"] == "xgboost"
    assert len(payload["forecasts"]) == 5

    missing = client.get(
        "/api/forecast",
        params={"store_id": "S999", "sku_id": "P9999", "horizon": 5},
    )
    assert missing.status_code == 404
