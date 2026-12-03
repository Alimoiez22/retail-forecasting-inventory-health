"""FastAPI service exposing sales history, inventory KPIs, forecasts, and an interactive dashboard."""

from __future__ import annotations

import os
from pathlib import Path

import pandas as pd
from fastapi import FastAPI, HTTPException, Query
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles

from src.models.predict import ForecastArtifacts, forecast_series, load_artifacts

STATIC_DIR = Path(__file__).resolve().parent / "static"


def _resolve_dirs() -> tuple[Path, Path]:
    data_dir = Path(os.environ.get("RETAIL_DATA_DIR", "data"))
    models_dir = Path(os.environ.get("RETAIL_MODELS_DIR", "models"))
    return data_dir, models_dir


def _load_sales(data_dir: Path) -> pd.DataFrame:
    sales_path = data_dir / "FactSales.csv"
    if not sales_path.exists():
        raise HTTPException(status_code=503, detail="FactSales.csv not found. Run ETL first.")
    df = pd.read_csv(sales_path)
    dim_store = data_dir / "DimStore.csv"
    dim_sku = data_dir / "DimSKU.csv"
    if dim_store.exists():
        df = df.merge(pd.read_csv(dim_store), on="store_id", how="left")
    if dim_sku.exists():
        df = df.merge(pd.read_csv(dim_sku), on="sku_id", how="left")
    return df


def _load_inventory(data_dir: Path) -> pd.DataFrame:
    inv_path = data_dir / "FactInventory.csv"
    if not inv_path.exists():
        raise HTTPException(status_code=503, detail="FactInventory.csv not found. Run ETL first.")
    return pd.read_csv(inv_path)


def create_app(data_dir: Path | None = None, models_dir: Path | None = None) -> FastAPI:
    """Create a FastAPI instance wired to the configured data and models directories."""
    app = FastAPI(
        title="Retail Sales Forecasting & Inventory Health API",
        version="1.0.0",
        description="Store x SKU demand forecasting, inventory KPIs, and Power BI-ready star schema service.",
    )
    if STATIC_DIR.exists():
        app.mount("/static", StaticFiles(directory=STATIC_DIR), name="static")

    def get_dirs() -> tuple[Path, Path]:
        if data_dir is not None and models_dir is not None:
            return data_dir, models_dir
        env_data, env_models = _resolve_dirs()
        return data_dir or env_data, models_dir or env_models

    @app.get("/", include_in_schema=False)
    def dashboard() -> FileResponse:
        index_path = STATIC_DIR / "index.html"
        if not index_path.exists():
            raise HTTPException(status_code=404, detail="Dashboard UI not found.")
        return FileResponse(index_path)

    @app.get("/health")
    def health() -> dict[str, object]:
        d_dir, m_dir = get_dirs()
        artifacts: ForecastArtifacts = load_artifacts(m_dir)
        sales_exists = (d_dir / "FactSales.csv").exists()
        inv_exists = (d_dir / "FactInventory.csv").exists()
        return {
            "status": "ok" if sales_exists and inv_exists else "degraded",
            "model_loaded": artifacts.model is not None,
            "fact_sales_ready": sales_exists,
            "fact_inventory_ready": inv_exists,
        }

    @app.get("/api/catalog")
    def catalog() -> dict[str, object]:
        d_dir, _ = get_dirs()
        sales_df = _load_sales(d_dir)
        stores = sorted(sales_df["store_id"].astype(str).unique().tolist())
        skus = sorted(sales_df["sku_id"].astype(str).unique().tolist())
        return {"stores": stores, "skus": skus}

    @app.get("/api/sales")
    def get_sales(
        store_id: str | None = Query(default=None),
        sku_id: str | None = Query(default=None),
        limit: int = Query(default=30, ge=1, le=365),
    ) -> dict[str, object]:
        d_dir, _ = get_dirs()
        df = _load_sales(d_dir)
        if store_id:
            df = df[df["store_id"] == store_id]
        if sku_id:
            df = df[df["sku_id"] == sku_id]
        if df.empty:
            raise HTTPException(status_code=404, detail="No matching sales records found.")
        df = df.sort_values("date").tail(limit)
        return {"count": len(df), "records": df.to_dict(orient="records")}

    @app.get("/api/inventory")
    def get_inventory(
        store_id: str | None = Query(default=None),
        sku_id: str | None = Query(default=None),
    ) -> dict[str, object]:
        d_dir, _ = get_dirs()
        df = _load_inventory(d_dir)
        if store_id:
            df = df[df["store_id"] == store_id]
        if sku_id:
            df = df[df["sku_id"] == sku_id]
        if df.empty:
            raise HTTPException(status_code=404, detail="No matching inventory records found.")
        latest = df.sort_values("date").groupby(["store_id", "sku_id"], as_index=False).tail(1)
        return {"count": len(latest), "records": latest.to_dict(orient="records")}

    @app.get("/api/forecast")
    def get_forecast(
        store_id: str = Query(..., min_length=1),
        sku_id: str = Query(..., min_length=1),
        horizon: int = Query(default=7, ge=1, le=365),
        promotion: int = Query(default=0, ge=0, le=1),
    ) -> dict[str, object]:
        d_dir, m_dir = get_dirs()
        sales_df = _load_sales(d_dir)
        artifacts = load_artifacts(m_dir)
        try:
            return forecast_series(
                sales_df=sales_df,
                store_id=store_id,
                sku_id=sku_id,
                horizon=horizon,
                promotion=promotion,
                artifacts=artifacts,
            )
        except KeyError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    return app


app = create_app()
