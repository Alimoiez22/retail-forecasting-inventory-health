"""Unit and integration tests for ETL schema validation, KPI computation, and star-schema exports."""

from pathlib import Path

import pandas as pd
import pytest

from src.data.etl import clean_sales_frame, compute_inventory_kpis, run_etl, validate_schema


def _sample_raw() -> pd.DataFrame:
    return pd.DataFrame(
        [
            {
                "date": "2024-01-01",
                "store_id": "S001",
                "sku_id": "P0001",
                "category": "Beverages",
                "region": "North",
                "inventory_level": 100,
                "units_sold": 20,
                "units_ordered": 0,
                "price": 10.0,
                "discount": 10.0,
                "promotion": 1,
            },
            {
                "date": "2024-01-02",
                "store_id": "S001",
                "sku_id": "P0001",
                "category": "Beverages",
                "region": "North",
                "inventory_level": 30,
                "units_sold": 20,
                "units_ordered": 0,
                "price": 10.0,
                "discount": 0.0,
                "promotion": 0,
            },
        ]
    )


def test_validate_schema_raises_on_missing_columns() -> None:
    df = pd.DataFrame({"date": ["2024-01-01"], "store_id": ["S001"]})
    with pytest.raises(ValueError, match="Missing required columns"):
        validate_schema(df)


def test_clean_sales_frame_deduplicates_and_clips_bounds() -> None:
    raw = _sample_raw()
    dup = raw.iloc[[0]].copy()
    dup["units_sold"] = -5
    dup["discount"] = 150
    combined = pd.concat([dup, raw], ignore_index=True)

    cleaned, stats = clean_sales_frame(combined)
    assert stats.rows_raw == 3
    assert stats.rows_clean == 2
    assert stats.rows_dropped == 1
    assert (cleaned["units_sold"] >= 0).all()
    assert (cleaned["discount"] <= 100).all()


def test_compute_inventory_kpis_flags_stockout_risk() -> None:
    cleaned, _ = clean_sales_frame(_sample_raw())
    enriched = compute_inventory_kpis(cleaned)

    # Day 1: inventory 100 / rolling demand 20 = 5.0 days -> healthy
    assert enriched.loc[0, "stock_cover_days"] == 5.0
    assert enriched.loc[0, "stockout_risk"] == 0
    # Day 2: inventory 30 / rolling demand 20 = 1.5 days (< 3.0) -> risk
    assert enriched.loc[1, "stock_cover_days"] == 1.5
    assert enriched.loc[1, "stockout_risk"] == 1
    assert enriched.loc[1, "sell_through_rate"] == pytest.approx(20 / 50, rel=1e-3)


def test_run_etl_writes_all_star_schema_tables(tmp_path: Path) -> None:
    raw_csv = tmp_path / "sales_data.csv"
    out_dir = tmp_path / "out"
    _sample_raw().to_csv(raw_csv, index=False)

    stats = run_etl(raw_path=raw_csv, output_dir=out_dir)
    assert stats.rows_clean == 2
    for filename in ("FactSales.csv", "FactInventory.csv", "DimStore.csv", "DimSKU.csv", "DimDate.csv"):
        assert (out_dir / filename).exists()
