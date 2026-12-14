import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
import json
import math

import joblib
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error

from src.data_loader import load_sales_data


FEATURE_COLUMNS = [
    "day_of_week",
    "month",
    "day_of_year",
    "sales_lag_1",
    "sales_lag_7",
    "sales_lag_14",
    "sales_lag_28",
    "sales_mean_7",
    "sales_mean_28",
]

HORIZONS = (7, 15, 30)


def add_features(data: pd.DataFrame) -> pd.DataFrame:
    """Create features using only sales available on or before each date."""
    result = data.sort_values(
        ["store", "item", "date"]
    ).copy().reset_index(drop=True)

    grouped = result.groupby(["store", "item"])["sales"]

    for lag in (1, 7, 14, 28):
        result[f"sales_lag_{lag}"] = grouped.shift(lag)

    result["sales_mean_7"] = grouped.transform(
        lambda values: values.shift(1).rolling(7).mean()
    )
    result["sales_mean_28"] = grouped.transform(
        lambda values: values.shift(1).rolling(28).mean()
    )

    result["day_of_week"] = result["date"].dt.day_of_week
    result["month"] = result["date"].dt.month
    result["day_of_year"] = result["date"].dt.day_of_year

    return result


def add_horizon_target(
    data: pd.DataFrame,
    horizon: int,
) -> pd.DataFrame:
    """For each date, calculate actual sales in the following N days."""
    result = data.copy()
    grouped = result.groupby(["store", "item"])["sales"]

    future_day_sales = [
        grouped.shift(-day)
        for day in range(1, horizon + 1)
    ]

    result[f"target_{horizon}d"] = sum(future_day_sales)
    result[f"target_end_{horizon}d"] = (
        result["date"] + pd.to_timedelta(horizon, unit="D")
    )

    return result

def weekly_seasonal_predictions(
    historical_data: pd.DataFrame,
    forecast_origins: pd.DataFrame,
    horizon: int,
) -> list[float]:
    """Forecast using the mean of the previous four matching weekdays."""
    history_by_product = {}

    for (store_id, item_id), group in historical_data.groupby(
        ["store", "item"]
    ):
        daily_sales = (
            group.groupby("date")["sales"]
            .sum()
            .sort_index()
        )

        date_index = pd.date_range(
            daily_sales.index.min(),
            daily_sales.index.max(),
            freq="D",
        )

        values = (
            daily_sales
            .reindex(date_index, fill_value=0)
            .astype(float)
            .tolist()
        )

        history_by_product[(store_id, item_id)] = (
            date_index[0],
            values,
        )

    predictions = []

    for row in forecast_origins.itertuples(index=False):
        key = (row.store, row.item)

        if key not in history_by_product:
            predictions.append(0.0)
            continue

        start_date, values = history_by_product[key]
        origin_date = pd.Timestamp(row.date)
        origin_index = (origin_date - start_date).days

        predicted_total = 0.0

        for future_day in range(1, horizon + 1):
            # Find the most recent matching weekday before this forecast day.
            first_week_back = (future_day + 6) // 7
            matching_sales = []

            for week_number in range(4):
                history_index = (
                    origin_index
                    + future_day
                    - 7 * (first_week_back + week_number)
                )

                if 0 <= history_index <= origin_index:
                    matching_sales.append(values[history_index])

            if matching_sales:
                daily_prediction = sum(matching_sales) / len(matching_sales)
            else:
                recent_values = values[max(0, origin_index - 27):origin_index + 1]
                daily_prediction = (
                    sum(recent_values) / len(recent_values)
                    if recent_values
                    else 0.0
                )

            predicted_total += daily_prediction

        predictions.append(predicted_total)

    return predictions

def train_horizon_model(
    featured_data: pd.DataFrame,
    horizon: int,
    validation_start: pd.Timestamp,
    final_date: pd.Timestamp,
):
    """Train one direct forecast model and measure it on later dates."""
    data = add_horizon_target(featured_data, horizon)
    target_column = f"target_{horizon}d"

    data = data.dropna(
        subset=FEATURE_COLUMNS + [target_column]
    )

    train_rows = data[
        data[f"target_end_{horizon}d"] < validation_start
    ]
    validation_rows = data[
        (data["date"] >= validation_start)
        & (data[f"target_end_{horizon}d"] <= final_date)
    ]

    if train_rows.empty or validation_rows.empty:
        raise ValueError(
            f"Not enough rows to train and validate the {horizon}-day model."
        )

    model = RandomForestRegressor(
        n_estimators=50,
        max_depth=14,
        min_samples_leaf=2,
        max_features=0.8,
        n_jobs=-1,
        random_state=42,
    )

    model.fit(
        train_rows[FEATURE_COLUMNS],
        train_rows[target_column],
    )

    predictions = model.predict(validation_rows[FEATURE_COLUMNS])
    predictions = predictions.clip(min=0)

    baseline_predictions = (
        validation_rows["sales_mean_28"] * horizon
    ).clip(lower=0)

    seasonal_predictions = weekly_seasonal_predictions(
        historical_data=featured_data,
        forecast_origins=validation_rows,
        horizon=horizon,
    )

    metrics = {
        "horizon_days": horizon,
        "training_rows": int(len(train_rows)),
        "validation_rows": int(len(validation_rows)),
        "model_mae_total_units": float(
            mean_absolute_error(
                validation_rows[target_column],
                predictions,
            )
        ),
        "model_rmse_total_units": float(
            math.sqrt(
                mean_squared_error(
                    validation_rows[target_column],
                    predictions,
                )
            )
        ),
        "baseline_mae_total_units": float(
            mean_absolute_error(
                validation_rows[target_column],
                baseline_predictions,
            )
        ),
        "baseline_rmse_total_units": float(
            math.sqrt(
                mean_squared_error(
                    validation_rows[target_column],
                    baseline_predictions,
                )
            )
        ),
                "weekly_seasonal_mae_total_units": float(
            mean_absolute_error(
                validation_rows[target_column],
                seasonal_predictions,
            )
        ),
        "weekly_seasonal_rmse_total_units": float(
            math.sqrt(
                mean_squared_error(
                    validation_rows[target_column],
                    seasonal_predictions,
                )
            )
        ),
    }

    return model, metrics


def _train_single_prophet_sarima(task: tuple):
    """Train Prophet (with SARIMA fallback) for a single store/item series."""
    from src.user_forecasting import fit_prophet_model, fit_sarima_model

    store_id, product_id, daily_sales = task
    last_date = pd.Timestamp(daily_sales.index.max())
    history_days = int(len(daily_sales))

    try:
        model = fit_prophet_model(daily_sales)
        return (str(store_id), str(product_id)), {
            "model_used": "prophet",
            "model": model,
            "last_date": last_date,
            "history_days": history_days,
        }
    except Exception:
        model = fit_sarima_model(daily_sales)
        return (str(store_id), str(product_id)), {
            "model_used": "sarima",
            "model": model,
            "last_date": last_date,
            "history_days": history_days,
        }


def train_and_save_prophet_sarima_models(
    sales: pd.DataFrame,
    output_path: Path = Path("models/prophet_sarima_models_compressed.joblib"),
    max_workers: int = 6,
) -> dict:
    """Pre-train Prophet (or SARIMA fallback) models for all series during training."""
    from src.user_forecasting import (
        PROPHET_MIN_HISTORY_DAYS,
        SARIMA_MIN_HISTORY_DAYS,
        SARIMA_ORDER,
        SARIMA_SEASONAL_ORDER,
        _prepare_daily_series,
    )

    min_days = min(PROPHET_MIN_HISTORY_DAYS, SARIMA_MIN_HISTORY_DAYS)
    tasks = []
    for (store_id, product_id), group in sales.groupby(
        ["store", "item"],
        dropna=False,
    ):
        daily_sales = _prepare_daily_series(group)
        if len(daily_sales) >= min_days:
            tasks.append((store_id, product_id, daily_sales))

    trained_models = {}
    with ThreadPoolExecutor(max_workers=max_workers) as executor:
        futures = [
            executor.submit(_train_single_prophet_sarima, task)
            for task in tasks
        ]
        for future in as_completed(futures):
            key, entry = future.result()
            trained_models[key] = entry

    bundle = {
        "models": trained_models,
        "horizons": HORIZONS,
        "prophet_params": {
            "yearly_seasonality": True,
            "weekly_seasonality": "auto",
            "daily_seasonality": False,
            "seasonality_mode": "multiplicative",
            "uncertainty_samples": 0,
        },
        "sarima_params": {
            "order": SARIMA_ORDER,
            "seasonal_order": SARIMA_SEASONAL_ORDER,
        },
    }

    output_path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(bundle, output_path, compress=3)
    return bundle


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Train and save direct-horizon Random Forest and Prophet+SARIMA models."
    )
    parser.add_argument(
        "--prophet-sarima-only",
        action="store_true",
        help="Train and save only the pre-trained Prophet+SARIMA model bundle.",
    )
    args = parser.parse_args()

    sales = load_sales_data("data/raw/train.csv")

    if not args.prophet_sarima_only:
        featured = add_features(sales)

        final_date = sales["date"].max()
        validation_start = final_date - pd.Timedelta(days=90)

        models = {}
        all_metrics = []

        for horizon in HORIZONS:
            model, metrics = train_horizon_model(
                featured_data=featured,
                horizon=horizon,
                validation_start=validation_start,
                final_date=final_date,
            )
            models[horizon] = model
            all_metrics.append(metrics)

            print(f"\n{horizon}-day model validation")
            for name, value in metrics.items():
                print(f"{name}: {value}")

        for horizon in HORIZONS:
            target_column = f"target_{horizon}d"
            all_rows = add_horizon_target(featured, horizon).dropna(
                subset=FEATURE_COLUMNS + [target_column]
            )

            final_model = RandomForestRegressor(
                n_estimators=50,
                max_depth=14,
                min_samples_leaf=2,
                max_features=0.8,
                n_jobs=-1,
                random_state=42,
            )
            final_model.fit(
                all_rows[FEATURE_COLUMNS],
                all_rows[target_column],
            )
            models[horizon] = final_model

        usable_rows = featured.dropna(subset=FEATURE_COLUMNS)

        selected_history = usable_rows[
            (usable_rows["store"] == 1)
            & (usable_rows["item"] == 1)
        ].sort_values("date")

        if selected_history.empty:
            raise ValueError("Could not find feature rows for store 1, item 1.")

        latest_features = selected_history.iloc[[-1]]
        latest_date = latest_features["date"].iloc[0]

        print("\nDirect forecasts for store 1, item 1")

        for horizon in HORIZONS:
            predicted_total = float(
                models[horizon].predict(latest_features[FEATURE_COLUMNS])[0]
            )
            predicted_total = max(0.0, predicted_total)

            print(
                f"{horizon} days after {latest_date.date()}: "
                f"{predicted_total:.2f} total units"
            )

        models_folder = Path("models")
        models_folder.mkdir(exist_ok=True)

        joblib.dump(
            {
                "models": models,
                "feature_columns": FEATURE_COLUMNS,
                "horizons": HORIZONS,
            },
            models_folder / "direct_horizon_models_compressed.joblib",
            compress=3,
        )

        with (models_folder / "horizon_validation_metrics.json").open(
            "w",
            encoding="utf-8",
        ) as metrics_file:
            json.dump(all_metrics, metrics_file, indent=2)

        print("\nSaved direct models to models/direct_horizon_models_compressed.joblib")
        print("Saved metrics to models/horizon_validation_metrics.json")

    ps_bundle = train_and_save_prophet_sarima_models(sales)
    print(
        f"\nSaved {len(ps_bundle['models'])} pre-trained Prophet/SARIMA models "
        "to models/prophet_sarima_models_compressed.joblib"
    )


if __name__ == "__main__":
    main()