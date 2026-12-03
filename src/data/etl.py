"""ETL pipeline: ingest raw retail sales data, compute inventory KPIs, and export star-schema tables."""

from __future__ import annotations

import argparse
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

REQUIRED_COLUMNS: tuple[str, ...] = (
    "date",
    "store_id",
    "sku_id",
    "inventory_level",
    "units_sold",
    "price",
    "discount",
    "promotion",
)

OPTIONAL_DEFAULTS: dict[str, object] = {
    "category": "General",
    "region": "Central",
    "units_ordered": 0.0,
    "seasonality": "Regular",
    "weather_condition": "Clear",
}

DEFAULT_RAW_PATH = Path("data/raw/sales_data.csv")
DEFAULT_OUTPUT_DIR = Path("data")
STOCKOUT_COVER_THRESHOLD_DAYS = 3.0


@dataclass(frozen=True)
class ETLStats:
    """Summary statistics from an ETL run."""

    rows_raw: int
    rows_clean: int
    rows_dropped: int
    stores: int
    skus: int


def validate_schema(df: pd.DataFrame) -> None:
    """Raise ValueError if any required column is missing."""
    missing = [col for col in REQUIRED_COLUMNS if col not in df.columns]
    if missing:
        raise ValueError(f"Missing required columns: {missing}")


def clean_sales_frame(df: pd.DataFrame) -> tuple[pd.DataFrame, ETLStats]:
    """Validate, clean, deduplicate, and normalize raw Store x SKU sales records."""
    validate_schema(df)
    rows_raw = len(df)
    cleaned = df.copy()

    for col, default in OPTIONAL_DEFAULTS.items():
        if col not in cleaned.columns:
            cleaned[col] = default
        else:
            cleaned[col] = cleaned[col].fillna(default)

    cleaned["date"] = pd.to_datetime(cleaned["date"], errors="coerce")
    cleaned["store_id"] = cleaned["store_id"].astype(str).str.strip()
    cleaned["sku_id"] = cleaned["sku_id"].astype(str).str.strip()
    cleaned = cleaned.dropna(subset=["date", "store_id", "sku_id"])
    cleaned = cleaned[(cleaned["store_id"] != "") & (cleaned["sku_id"] != "")]

    numeric_nonneg = ("inventory_level", "units_sold", "units_ordered", "price")
    for col in numeric_nonneg:
        cleaned[col] = pd.to_numeric(cleaned[col], errors="coerce").fillna(0.0).clip(lower=0.0)

    cleaned["discount"] = pd.to_numeric(cleaned["discount"], errors="coerce").fillna(0.0).clip(0.0, 100.0)
    cleaned["promotion"] = (pd.to_numeric(cleaned["promotion"], errors="coerce").fillna(0) > 0).astype(int)

    for col in ("category", "region", "seasonality", "weather_condition"):
        cleaned[col] = cleaned[col].astype(str).str.strip().replace({"": str(OPTIONAL_DEFAULTS[col])})

    cleaned = cleaned.sort_values(["store_id", "sku_id", "date"]).drop_duplicates(
        subset=["date", "store_id", "sku_id"], keep="last"
    )
    cleaned = cleaned.reset_index(drop=True)

    rows_clean = len(cleaned)
    stats = ETLStats(
        rows_raw=rows_raw,
        rows_clean=rows_clean,
        rows_dropped=rows_raw - rows_clean,
        stores=int(cleaned["store_id"].nunique()),
        skus=int(cleaned["sku_id"].nunique()),
    )
    return cleaned, stats


def compute_inventory_kpis(df: pd.DataFrame) -> pd.DataFrame:
    """Compute rolling demand baseline, stock cover (days), stockout risk, and sell-through rate."""
    ordered = df.sort_values(["store_id", "sku_id", "date"]).copy()

    rolling_7d = (
        ordered.groupby(["store_id", "sku_id"], sort=False)["units_sold"]
        .transform(lambda s: s.rolling(window=7, min_periods=1).mean())
    )
    demand_rate = np.maximum(rolling_7d, 1.0)
    stock_cover = np.round(ordered["inventory_level"] / demand_rate, 2)
    stockout_risk = ((stock_cover < STOCKOUT_COVER_THRESHOLD_DAYS) | (ordered["inventory_level"] <= 0)).astype(int)

    total_available = ordered["units_sold"] + ordered["inventory_level"]
    sell_through = np.where(total_available > 0, ordered["units_sold"] / total_available, 0.0)

    ordered["rolling_7d_demand"] = np.round(rolling_7d, 2)
    ordered["stock_cover_days"] = stock_cover
    ordered["stockout_risk"] = stockout_risk
    ordered["sell_through_rate"] = np.round(np.clip(sell_through, 0.0, 1.0), 4)
    return ordered


def build_star_schema(enriched: pd.DataFrame) -> dict[str, pd.DataFrame]:
    """Produce Power BI-ready fact and dimension tables from the enriched dataset."""
    fact_sales = enriched[
        [
            "date",
            "store_id",
            "sku_id",
            "units_sold",
            "price",
            "discount",
            "promotion",
            "seasonality",
            "weather_condition",
        ]
    ].copy()
    fact_sales["gross_revenue"] = np.round(fact_sales["units_sold"] * fact_sales["price"], 2)
    fact_sales["net_revenue"] = np.round(
        fact_sales["units_sold"] * fact_sales["price"] * (1.0 - fact_sales["discount"] / 100.0), 2
    )
    fact_sales["date"] = fact_sales["date"].dt.strftime("%Y-%m-%d")

    fact_inventory = enriched[
        [
            "date",
            "store_id",
            "sku_id",
            "inventory_level",
            "units_ordered",
            "units_sold",
            "rolling_7d_demand",
            "stock_cover_days",
            "stockout_risk",
            "sell_through_rate",
        ]
    ].copy()
    fact_inventory["date"] = fact_inventory["date"].dt.strftime("%Y-%m-%d")

    dim_store = (
        enriched[["store_id", "region"]]
        .drop_duplicates(subset=["store_id"])
        .sort_values("store_id")
        .reset_index(drop=True)
    )
    dim_sku = (
        enriched[["sku_id", "category"]]
        .drop_duplicates(subset=["sku_id"])
        .sort_values("sku_id")
        .reset_index(drop=True)
    )
    unique_dates = pd.DataFrame({"date": sorted(enriched["date"].unique())})
    unique_dates["year"] = unique_dates["date"].dt.year
    unique_dates["month"] = unique_dates["date"].dt.month
    unique_dates["month_name"] = unique_dates["date"].dt.strftime("%b")
    unique_dates["day_of_week"] = unique_dates["date"].dt.dayofweek
    unique_dates["day_name"] = unique_dates["date"].dt.strftime("%a")
    unique_dates["is_weekend"] = (unique_dates["day_of_week"] >= 5).astype(int)
    unique_dates["date"] = unique_dates["date"].dt.strftime("%Y-%m-%d")

    return {
        "FactSales": fact_sales,
        "FactInventory": fact_inventory,
        "DimStore": dim_store,
        "DimSKU": dim_sku,
        "DimDate": unique_dates,
    }


def run_etl(raw_path: Path = DEFAULT_RAW_PATH, output_dir: Path = DEFAULT_OUTPUT_DIR) -> ETLStats:
    """Execute the full ETL pipeline from raw CSV to star-schema CSV outputs."""
    if not raw_path.exists():
        raise FileNotFoundError(f"Raw sales file not found: {raw_path}")

    raw_df = pd.read_csv(raw_path)
    cleaned, stats = clean_sales_frame(raw_df)
    enriched = compute_inventory_kpis(cleaned)
    tables = build_star_schema(enriched)

    output_dir.mkdir(parents=True, exist_ok=True)
    for name, table in tables.items():
        table.to_csv(output_dir / f"{name}.csv", index=False)

    return stats


def main() -> None:
    parser = argparse.ArgumentParser(description="Run retail sales ETL and build star-schema CSV tables.")
    parser.add_argument("--input", type=Path, default=DEFAULT_RAW_PATH, help="Path to raw sales_data.csv")
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR, help="Directory for output tables")
    args = parser.parse_args()

    stats = run_etl(raw_path=args.input, output_dir=args.output_dir)
    print(
        f"ETL complete: {stats.rows_clean} clean rows ({stats.rows_dropped} dropped) "
        f"across {stats.stores} stores and {stats.skus} SKUs -> {args.output_dir}"
    )


if __name__ == "__main__":
    main()
