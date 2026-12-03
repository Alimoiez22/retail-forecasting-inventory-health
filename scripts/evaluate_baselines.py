"""Evaluate XGBoost against naive and seasonal baselines and generate benchmark plots."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

ROOT_DIR = Path(__file__).resolve().parents[1]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from src.models.train import train_and_evaluate  # noqa: E402


def generate_plots(data_dir: Path, metadata: dict[str, object], images_dir: Path) -> None:
    """Render benchmark comparison and inventory KPI charts from real run outputs."""
    images_dir.mkdir(parents=True, exist_ok=True)
    metrics = metadata["metrics"]

    # 1. Baseline vs XGBoost MAPE chart
    labels = ["XGBoost", "28d Rolling Mean", "Seasonal Naive (Lag 7)", "Naive (Lag 1)"]
    mapes = [
        metrics["xgboost"]["mape"],
        metrics["rolling_mean_28d"]["mape"],
        metrics["seasonal_naive_lag7"]["mape"],
        metrics["naive_lag1"]["mape"],
    ]
    colors = ["#0b6e8a", "#64748b", "#94a3b8", "#cbd5e1"]

    fig, ax = plt.subplots(figsize=(8.2, 4.2), dpi=150)
    bars = ax.barh(labels[::-1], mapes[::-1], color=colors[::-1])
    ax.set_xlabel("Chronological Validation MAPE (%) — lower is better")
    ax.set_title("Store × SKU Demand Forecasting: XGBoost vs. Simple Baselines")
    ax.grid(axis="x", linestyle="--", alpha=0.4)
    for bar, val in zip(bars, mapes[::-1], strict=True):
        ax.text(val + 0.5, bar.get_y() + bar.get_height() / 2, f"{val:.2f}%", va="center", fontsize=9)
    fig.tight_layout()
    fig.savefig(images_dir / "forecast_comparison.png")
    plt.close(fig)

    # 2. Sample Store x SKU forecast vs actuals + stock cover KPI
    fc_path = data_dir / "FactForecast.csv"
    inv_path = data_dir / "FactInventory.csv"
    if fc_path.exists() and inv_path.exists():
        fc = pd.read_csv(fc_path)
        inv = pd.read_csv(inv_path)
        sample = fc[(fc["store_id"] == fc["store_id"].iloc[0]) & (fc["sku_id"] == fc["sku_id"].iloc[0])].tail(45)

        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.0, 4.2), dpi=150)
        x = range(len(sample))
        ax1.plot(x, sample["units_sold"], label="Actual", color="#16242e", linewidth=1.6)
        ax1.plot(
            x,
            sample["predicted_demand"],
            label="XGBoost Forecast",
            color="#0b6e8a",
            linestyle="--",
            linewidth=1.8,
        )
        ax1.fill_between(x, sample["confidence_lower"], sample["confidence_upper"], color="#0b6e8a", alpha=0.15)
        ax1.set_title(f"Validation Trace ({sample['store_id'].iloc[0]} / {sample['sku_id'].iloc[0]})")
        ax1.set_ylabel("Units Sold")
        ax1.legend(fontsize=8)
        ax1.grid(alpha=0.3)

        latest_inv = inv.sort_values("date").groupby(["store_id", "sku_id"], as_index=False).tail(1)
        ax2.hist(latest_inv["stock_cover_days"].clip(upper=20), bins=16, color="#0b6e8a", edgecolor="#ffffff")
        ax2.axvline(3.0, color="#b91c1c", linestyle="--", linewidth=1.5, label="Stockout Risk (<3d)")
        ax2.set_title("Latest Stock Cover Distribution Across Store × SKUs")
        ax2.set_xlabel("Stock Cover (days, clipped at 20)")
        ax2.set_ylabel("Series Count")
        ax2.legend(fontsize=8)
        ax2.grid(alpha=0.3)

        fig.tight_layout()
        fig.savefig(images_dir / "inventory_kpis.png")
        plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description="Run chronological model + baseline evaluation.")
    parser.add_argument("--data-dir", type=Path, default=Path("data"))
    parser.add_argument("--models-dir", type=Path, default=Path("models"))
    parser.add_argument("--docs-dir", type=Path, default=Path("docs"))
    args = parser.parse_args()

    metadata = train_and_evaluate(data_dir=args.data_dir, models_dir=args.models_dir)
    args.docs_dir.mkdir(parents=True, exist_ok=True)
    metrics_path = args.docs_dir / "results_metrics.json"
    metrics_path.write_text(json.dumps(metadata["metrics"], indent=2), encoding="utf-8")
    generate_plots(args.data_dir, metadata, args.docs_dir / "images")
    print(f"Saved evaluation metrics to {metrics_path} and charts to {args.docs_dir / 'images'}")


if __name__ == "__main__":
    main()
