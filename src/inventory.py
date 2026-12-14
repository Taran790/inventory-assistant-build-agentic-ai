import argparse
from math import ceil, sqrt
from pathlib import Path
from statistics import NormalDist

import pandas as pd

from src.data_loader import load_sales_data
from src.user_forecasting import forecast_uploaded_sales


OUTPUT_FILE = Path("data/processed/user_reorder_plan.csv")


def load_inventory_data(file_path) -> pd.DataFrame:
    """Load and validate an uploaded inventory CSV."""
    if isinstance(file_path, (str, Path)):
        path = Path(file_path)
        if not path.exists():
            raise FileNotFoundError(f"Could not find inventory CSV: {path}")
        source = path
    else:
        source = file_path

    try:
        inventory = pd.read_csv(source)
    except Exception as error:
        raise ValueError(f"Could not read inventory CSV: {error}") from error

    inventory.columns = [
        str(column).strip()
        for column in inventory.columns
    ]

    rename_columns = {}

    if "product_id" in inventory.columns and "item" not in inventory.columns:
        rename_columns["product_id"] = "item"

    if "store_id" in inventory.columns and "store" not in inventory.columns:
        rename_columns["store_id"] = "store"

    inventory = inventory.rename(columns=rename_columns)

    # For a single-store file, use the same default as the sales loader.
    if "store" not in inventory.columns:
        inventory["store"] = "Store 1"

    required = {"store", "item", "on_hand", "lead_time_days"}
    missing = required - set(inventory.columns)

    if missing:
        raise ValueError(
            "Inventory CSV is missing required columns: "
            + ", ".join(sorted(missing))
        )

    inventory = inventory.copy()

    numeric_defaults = {
        "service_level": 0.95,
        "target_days": 30,
        "on_order": 0,
        "backorders": 0,
    }

    for column, default in numeric_defaults.items():
        if column not in inventory.columns:
            inventory[column] = default
        inventory[column] = pd.to_numeric(
            inventory[column],
            errors="coerce",
        ).fillna(default)

    for column in (
        "on_hand",
        "lead_time_days",
        "service_level",
        "target_days",
        "on_order",
        "backorders",
    ):
        if column in ("on_hand", "lead_time_days"):
            inventory[column] = pd.to_numeric(
                inventory[column],
                errors="coerce",
            )

        if inventory[column].isna().any():
            raise ValueError(
                f"Inventory column '{column}' has missing or invalid values."
            )

    if (inventory["on_hand"] < 0).any():
        raise ValueError("on_hand cannot be negative.")

    if (inventory["on_order"] < 0).any():
        raise ValueError("on_order cannot be negative.")

    if (inventory["backorders"] < 0).any():
        raise ValueError("backorders cannot be negative.")

    if (inventory["lead_time_days"] <= 0).any():
        raise ValueError("lead_time_days must be greater than zero.")

    if (
        (inventory["service_level"] <= 0)
        | (inventory["service_level"] >= 1)
    ).any():
        raise ValueError("service_level must be between 0 and 1.")

    if (inventory["target_days"] <= 0).any():
        raise ValueError("target_days must be greater than zero.")

    if inventory[["store", "item"]].isna().any().any():
        raise ValueError("Store and product IDs cannot be blank.")

    inventory["_store_key"] = (
        inventory["store"].astype("string").str.strip()
    )
    inventory["_item_key"] = (
        inventory["item"].astype("string").str.strip()
    )

    duplicate_keys = inventory.duplicated(
        subset=["_store_key", "_item_key"]
    )
    if duplicate_keys.any():
        raise ValueError(
            "Inventory CSV has duplicate store/product rows."
        )

    return inventory


def calculate_user_reorder_plan(
    sales: pd.DataFrame,
    forecasts: pd.DataFrame,
    inventory: pd.DataFrame,
) -> pd.DataFrame:
    """Join 30-day forecasts to stock inputs and calculate reorder advice."""
    forecast_30 = forecasts[
        forecasts["horizon_days"] == 30
    ].copy()

    forecast_30["_store_key"] = (
        forecast_30["store"].astype("string").str.strip()
    )
    forecast_30["_item_key"] = (
        forecast_30["product_id"].astype("string").str.strip()
    )

    forecast_lookup = forecast_30.set_index(
        ["_store_key", "_item_key"]
    ).to_dict("index")

    sales_copy = sales.copy()
    sales_copy["_store_key"] = (
        sales_copy["store"].astype("string").str.strip()
    )
    sales_copy["_item_key"] = (
        sales_copy["item"].astype("string").str.strip()
    )

    sales_groups = {
        key: group
        for key, group in sales_copy.groupby(
            ["_store_key", "_item_key"],
            dropna=False,
        )
    }

    results = []

    for row in inventory.to_dict("records"):
        key = (row["_store_key"], row["_item_key"])
        forecast = forecast_lookup.get(key)
        history = sales_groups.get(key)

        on_hand = float(row["on_hand"])
        on_order = float(row["on_order"])
        backorders = float(row["backorders"])
        inventory_position = on_hand + on_order - backorders

        if forecast is None or history is None:
            results.append(
                {
                    "store": row["store"],
                    "product_id": row["item"],
                    "on_hand": on_hand,
                    "status": "No matching sales forecast",
                    "suggested_order_qty": 0,
                    "requires_human_approval": False,
                    "model_used": None,
                    "note": "Check that the product and store IDs match both files.",
                }
            )
            continue

        predicted_30_day_units = float(forecast["forecast_units"])
        daily_forecast = max(0.0, predicted_30_day_units / 30)

        daily_history = (
            history.groupby("date")["sales"]
            .sum()
            .sort_index()
        )
        full_dates = pd.date_range(
            daily_history.index.min(),
            daily_history.index.max(),
            freq="D",
        )
        daily_history = daily_history.reindex(
            full_dates,
            fill_value=0,
        )
        recent_history = daily_history.tail(28)

        demand_std = float(recent_history.std(ddof=1))
        if pd.isna(demand_std):
            demand_std = 0.0

        lead_time = float(row["lead_time_days"])
        service_level = float(row["service_level"])
        target_days = float(row["target_days"])

        # Convert service level to the corresponding standard normal z-score.
        z_score = NormalDist().inv_cdf(service_level)

        safety_stock = ceil(
            z_score * demand_std * sqrt(lead_time)
        )
        reorder_point = ceil(
            daily_forecast * lead_time + safety_stock
        )
        target_stock = ceil(
            daily_forecast * (lead_time + target_days)
            + safety_stock
        )

        if inventory_position <= 0:
            status = "Out of stock"
        elif inventory_position <= reorder_point:
            status = "Reorder now"
        elif (
            daily_forecast > 0
            and inventory_position / daily_forecast > target_days * 1.5
        ):
            status = "Excess cover"
        else:
            status = "Healthy"

        if status in ("Out of stock", "Reorder now"):
            suggested_qty = max(
                0,
                ceil(target_stock - inventory_position),
            )
        else:
            suggested_qty = 0

        days_of_cover = (
            inventory_position / daily_forecast
            if daily_forecast > 0
            else None
        )

        results.append(
            {
                "store": row["store"],
                "product_id": row["item"],
                "on_hand": on_hand,
                "on_order": on_order,
                "backorders": backorders,
                "inventory_position": inventory_position,
                "forecast_30_day_units": round(
                    predicted_30_day_units,
                    2,
                ),
                "forecast_daily_units": round(daily_forecast, 2),
                "lead_time_days": lead_time,
                "service_level": service_level,
                "safety_stock": safety_stock,
                "reorder_point": reorder_point,
                "target_stock": target_stock,
                "suggested_order_qty": suggested_qty,
                "days_of_cover": (
                    round(days_of_cover, 1)
                    if days_of_cover is not None
                    else None
                ),
                "status": status,
                "requires_human_approval": suggested_qty > 0,
                "forecast_confidence": forecast["confidence"],
                "forecast_method": forecast["method"],
                "model_used": forecast.get("model_used", forecast["method"]),
                "note": forecast["note"],
            }
        )

    return pd.DataFrame(results)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Create inventory reorder recommendations."
    )
    parser.add_argument(
        "sales_csv",
        help="Sales CSV path in a supported format.",
    )
    parser.add_argument(
        "inventory_csv",
        help="Inventory CSV with product IDs and stock inputs.",
    )
    args = parser.parse_args()

    sales = load_sales_data(args.sales_csv)
    inventory = load_inventory_data(args.inventory_csv)
    forecasts = forecast_uploaded_sales(sales)

    plan = calculate_user_reorder_plan(
        sales=sales,
        forecasts=forecasts,
        inventory=inventory,
    )

    OUTPUT_FILE.parent.mkdir(parents=True, exist_ok=True)
    plan.to_csv(OUTPUT_FILE, index=False)

    print("\nReorder plan:")
    print(plan.to_string(index=False))
    print(f"\nSaved plan to {OUTPUT_FILE}")
    print("Suggestions require human review; no orders are placed.")


if __name__ == "__main__":
    main()