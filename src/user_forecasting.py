import argparse
import logging
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from src.data_loader import load_sales_data
from src.forecast_demo import FEATURE_COLUMNS, add_features


MODEL_FILE = Path("models/direct_horizon_models_compressed.joblib")
PROPHET_SARIMA_MODEL_FILE = Path("models/prophet_sarima_models_compressed.joblib")
OUTPUT_FILE = Path("data/processed/user_forecasts.csv")
HORIZONS = (7, 15, 30)
RF_MIN_HISTORY_DAYS = 29
PROPHET_MIN_HISTORY_DAYS = 28
SARIMA_MIN_HISTORY_DAYS = 28
SARIMA_ORDER = (0, 1, 1)
SARIMA_SEASONAL_ORDER = (0, 1, 1, 7)


class ForecastingError(RuntimeError):
    """Raised when forecasting fails and no forecast can be safely produced."""


def _validate_horizons(horizons) -> tuple[int, ...]:
    """Validate requested forecast horizons against supported horizons."""
    horizon_tuple = tuple(int(h) for h in horizons)
    if not horizon_tuple:
        raise ValueError("At least one forecast horizon is required.")

    unsupported = [h for h in horizon_tuple if h not in HORIZONS]
    if unsupported:
        raise ValueError(
            f"Unsupported horizon(s): {unsupported}. "
            f"Supported horizons are {HORIZONS}."
        )
    return horizon_tuple


def _validate_sales_dataframe(sales: pd.DataFrame) -> pd.DataFrame:
    """Validate normalized sales data before invoking any forecast model."""
    if not isinstance(sales, pd.DataFrame) or sales.empty:
        raise ValueError("Sales data cannot be empty.")

    required = {"date", "store", "item", "sales"}
    missing = required - set(sales.columns)
    if missing:
        raise ValueError(
            "Sales dataframe is missing required columns: "
            + ", ".join(sorted(missing))
        )

    validated = sales.copy()
    validated["date"] = pd.to_datetime(validated["date"], errors="coerce")
    validated["sales"] = pd.to_numeric(validated["sales"], errors="coerce")

    if validated["date"].isna().any():
        raise ValueError("Sales data contains invalid or missing dates.")

    if (
        validated["sales"].isna().any()
        or not np.isfinite(validated["sales"].to_numpy(dtype=float)).all()
    ):
        raise ValueError(
            "Sales data contains missing or non-finite sales values."
        )

    if (validated["sales"] < 0).any():
        raise ValueError("Sales values cannot be negative.")

    if validated["store"].isna().any() or validated["item"].isna().any():
        raise ValueError("Store and product IDs cannot be blank.")

    if (
        validated["store"].astype("string").str.strip().eq("").any()
        or validated["item"].astype("string").str.strip().eq("").any()
    ):
        raise ValueError("Store and product IDs cannot be blank.")

    return validated


def _prepare_daily_series(group: pd.DataFrame) -> pd.Series:
    """Aggregate daily sales and fill missing calendar dates with zero."""
    daily_sales = group.groupby("date")["sales"].sum().sort_index()
    full_dates = pd.date_range(
        daily_sales.index.min(),
        daily_sales.index.max(),
        freq="D",
    )
    return daily_sales.reindex(full_dates, fill_value=0)


def _short_history_fallback_rows(
    store_id,
    product_id,
    daily_sales: pd.Series,
    history_days: int,
    horizons: tuple[int, ...],
) -> list[dict]:
    """Build baseline forecast rows using the recent daily average."""
    recent_window = min(7, history_days)
    average_daily_sales = float(daily_sales.tail(recent_window).mean())
    fallback_label = f"{recent_window}-day average fallback"

    return [
        {
            "store": store_id,
            "product_id": product_id,
            "horizon_days": horizon,
            "forecast_units": round(
                max(0.0, average_daily_sales * horizon),
                2,
            ),
            "method": fallback_label,
            "model_used": fallback_label,
            "history_days": history_days,
            "confidence": "low",
            "note": (
                "Short history; this is a simple baseline, "
                "not a trained-model forecast."
            ),
        }
        for horizon in horizons
    ]


def _validate_daily_predictions(
    predictions,
    expected_steps: int,
    model_name: str,
) -> np.ndarray:
    """Ensure a model produced finite daily predictions of expected length."""
    if predictions is None:
        raise ValueError(f"{model_name} returned None.")

    array = np.asarray(predictions, dtype=float)
    if array.ndim != 1 or len(array) != expected_steps:
        raise ValueError(
            f"{model_name} returned {array.shape} instead of ({expected_steps},)."
        )

    if not np.isfinite(array).all():
        raise ValueError(f"{model_name} produced non-finite predictions.")

    return np.clip(array, 0.0, None)


def fit_prophet_model(daily_sales: pd.Series):
    """Fit and return a Prophet model on a daily sales series."""
    if len(daily_sales) < PROPHET_MIN_HISTORY_DAYS:
        raise ValueError(
            f"Prophet requires at least {PROPHET_MIN_HISTORY_DAYS} days of history."
        )

    positive_days = int((daily_sales > 0).sum())
    zero_fraction = float((daily_sales == 0).mean())
    if positive_days < 14 or zero_fraction > 0.5:
        raise ValueError(
            "Series has sparse/intermittent demand "
            f"({positive_days} positive days, {zero_fraction:.0%} zeros); "
            "multiplicative Prophet is unsuitable."
        )

    from prophet import Prophet

    logging.getLogger("cmdstanpy").setLevel(logging.WARNING)
    logging.getLogger("prophet").setLevel(logging.WARNING)

    train_df = pd.DataFrame(
        {
            "ds": pd.to_datetime(daily_sales.index),
            "y": daily_sales.to_numpy(dtype=float),
        }
    )

    model = Prophet(
        yearly_seasonality="auto",
        weekly_seasonality="auto",
        daily_seasonality=False,
        seasonality_mode="multiplicative",
        uncertainty_samples=0,
    )
    model.fit(train_df)
    return model


def fit_sarima_model(daily_sales: pd.Series):
    """Fit and return a SARIMA result object on a daily sales series."""
    if len(daily_sales) < SARIMA_MIN_HISTORY_DAYS:
        raise ValueError(
            f"SARIMA requires at least {SARIMA_MIN_HISTORY_DAYS} days of history."
        )

    from statsmodels.tsa.statespace.sarimax import SARIMAX

    series = daily_sales.astype(float)
    model = SARIMAX(
        series,
        order=SARIMA_ORDER,
        seasonal_order=SARIMA_SEASONAL_ORDER,
        enforce_stationarity=True,
        enforce_invertibility=True,
    )
    return model.fit(disp=False, maxiter=100)


def fit_predict_prophet(
    daily_sales: pd.Series,
    horizon: int,
) -> np.ndarray:
    """Fit Prophet on a daily sales series and return daily predictions."""
    if horizon <= 0 or horizon not in HORIZONS:
        raise ValueError(
            f"Unsupported horizon {horizon}. Supported horizons are {HORIZONS}."
        )

    model = fit_prophet_model(daily_sales)
    future = model.make_future_dataframe(
        periods=horizon,
        include_history=False,
    )
    forecast_df = model.predict(future)
    raw_yhat = forecast_df["yhat"].to_numpy(dtype=float)
    if (
        np.isfinite(raw_yhat).all()
        and raw_yhat.max() <= 0
        and float(daily_sales.sum()) > 0
    ):
        raise ValueError(
            "Prophet produced non-positive predictions on positive historical sales."
        )

    return _validate_daily_predictions(
        raw_yhat,
        expected_steps=horizon,
        model_name="Prophet",
    )


def fit_predict_sarima(
    daily_sales: pd.Series,
    horizon: int,
) -> np.ndarray:
    """Fit SARIMA on a daily sales series and return daily predictions."""
    if horizon <= 0 or horizon not in HORIZONS:
        raise ValueError(
            f"Unsupported horizon {horizon}. Supported horizons are {HORIZONS}."
        )

    fitted = fit_sarima_model(daily_sales)
    raw_forecast = fitted.forecast(steps=horizon)
    return _validate_daily_predictions(
        raw_forecast,
        expected_steps=horizon,
        model_name="SARIMA",
    )


def _load_pretrained_prophet_sarima_bundle() -> dict:
    """Load pre-trained Prophet/SARIMA artifacts if present on disk."""
    if not PROPHET_SARIMA_MODEL_FILE.exists():
        return {}
    bundle = joblib.load(PROPHET_SARIMA_MODEL_FILE)
    return bundle.get("models", {})


def _predict_from_pretrained_entry(
    entry: dict,
    daily_sales: pd.Series,
    horizon: int,
) -> np.ndarray:
    """Run inference using an already-trained Prophet or SARIMA model."""
    model_used = entry["model_used"]
    model = entry["model"]

    if model_used == "prophet":
        start_date = pd.Timestamp(daily_sales.index.max()) + pd.Timedelta(days=1)
        future = pd.DataFrame(
            {"ds": pd.date_range(start_date, periods=horizon, freq="D")}
        )
        forecast_df = model.predict(future)
        return _validate_daily_predictions(
            forecast_df["yhat"].to_numpy(dtype=float),
            expected_steps=horizon,
            model_name="Prophet",
        )

    if model_used == "sarima":
        raw_forecast = model.forecast(steps=horizon)
        return _validate_daily_predictions(
            raw_forecast,
            expected_steps=horizon,
            model_name="SARIMA",
        )

    raise ValueError(f"Unsupported pre-trained model_used value: {model_used}")


def forecast_uploaded_sales(
    sales: pd.DataFrame,
    horizons: tuple[int, ...] = HORIZONS,
) -> pd.DataFrame:
    """Forecast each uploaded store/product series using Random Forest."""
    horizon_tuple = _validate_horizons(horizons)
    validated_sales = _validate_sales_dataframe(sales)

    if not MODEL_FILE.exists():
        raise FileNotFoundError(
            "Trained models not found. Run "
            "'python -m src.forecast_demo' first."
        )

    model_bundle = joblib.load(MODEL_FILE)
    models = model_bundle["models"]

    results = []
    batch_rows = []
    batch_meta = []

    for (store_id, product_id), group in validated_sales.groupby(
        ["store", "item"],
        dropna=False,
    ):
        daily_sales = _prepare_daily_series(group)
        history_days = len(daily_sales)

        if history_days >= RF_MIN_HISTORY_DAYS:
            # The latest row only requires 29 days of history (28 lags + 1).
            tail_sales = daily_sales.tail(RF_MIN_HISTORY_DAYS + 6)
            history = pd.DataFrame(
                {
                    "date": tail_sales.index,
                    "store": store_id,
                    "item": product_id,
                    "sales": tail_sales.to_numpy(),
                }
            )
            featured = add_features(history)
            usable = featured.dropna(subset=FEATURE_COLUMNS)

            if not usable.empty:
                batch_rows.append(usable.iloc[-1][FEATURE_COLUMNS])
                batch_meta.append((store_id, product_id, history_days))
                continue

        results.extend(
            _short_history_fallback_rows(
                store_id=store_id,
                product_id=product_id,
                daily_sales=daily_sales,
                history_days=history_days,
                horizons=horizon_tuple,
            )
        )

    if batch_rows:
        feature_matrix = pd.DataFrame(batch_rows).reset_index(drop=True)
        predictions_by_horizon = {
            horizon: models[horizon].predict(feature_matrix)
            for horizon in horizon_tuple
        }

        for row_idx, (store_id, product_id, history_days) in enumerate(
            batch_meta
        ):
            confidence = "low" if history_days < 90 else "medium"
            for horizon in horizon_tuple:
                prediction = float(predictions_by_horizon[horizon][row_idx])
                results.append(
                    {
                        "store": store_id,
                        "product_id": product_id,
                        "horizon_days": horizon,
                        "forecast_units": round(max(0.0, prediction), 2),
                        "method": "Kaggle-trained Random Forest",
                        "model_used": "random_forest",
                        "history_days": history_days,
                        "confidence": confidence,
                        "note": (
                            "Model was trained on Kaggle data; "
                            "check fit to this business."
                        ),
                    }
                )

    return pd.DataFrame(results)


def forecast_uploaded_sales_prophet_sarima(
    sales: pd.DataFrame,
    horizons: tuple[int, ...] = HORIZONS,
) -> pd.DataFrame:
    """Forecast each series using pre-trained Prophet/SARIMA when available."""
    horizon_tuple = _validate_horizons(horizons)
    validated_sales = _validate_sales_dataframe(sales)
    max_horizon = max(horizon_tuple)
    pretrained_models = _load_pretrained_prophet_sarima_bundle()

    results = []

    for (store_id, product_id), group in validated_sales.groupby(
        ["store", "item"],
        dropna=False,
    ):
        daily_sales = _prepare_daily_series(group)
        history_days = len(daily_sales)

        if history_days < min(PROPHET_MIN_HISTORY_DAYS, SARIMA_MIN_HISTORY_DAYS):
            results.extend(
                _short_history_fallback_rows(
                    store_id=store_id,
                    product_id=product_id,
                    daily_sales=daily_sales,
                    history_days=history_days,
                    horizons=horizon_tuple,
                )
            )
            continue

        model_used = None
        method_label = None
        note = None
        daily_predictions = None
        prophet_error = None

        pretrained_key = (str(store_id), str(product_id))
        pretrained_entry = pretrained_models.get(pretrained_key)
        if pretrained_entry is not None and (
            pd.Timestamp(daily_sales.index.max())
            == pd.Timestamp(pretrained_entry["last_date"])
            and int(history_days) == int(pretrained_entry["history_days"])
        ):
            try:
                daily_predictions = _predict_from_pretrained_entry(
                    pretrained_entry,
                    daily_sales,
                    max_horizon,
                )
                model_used = pretrained_entry["model_used"]
                if model_used == "prophet":
                    method_label = "Prophet (pre-trained)"
                    note = (
                        "Forecast generated from pre-trained Prophet model "
                        "without retraining on upload."
                    )
                else:
                    method_label = "SARIMA (pre-trained fallback)"
                    note = (
                        "Forecast generated from pre-trained SARIMA fallback "
                        "model without retraining on upload."
                    )
            except Exception:
                daily_predictions = None

        if daily_predictions is None and history_days >= PROPHET_MIN_HISTORY_DAYS:
            try:
                raw_prophet = fit_predict_prophet(daily_sales, max_horizon)
                daily_predictions = _validate_daily_predictions(
                    raw_prophet,
                    expected_steps=max_horizon,
                    model_name="Prophet",
                )
                model_used = "prophet"
                method_label = "Prophet"
                note = (
                    "Forecast generated from uploaded daily sales "
                    "using Prophet."
                )
            except Exception as error:
                prophet_error = error

        if daily_predictions is None:
            if history_days < SARIMA_MIN_HISTORY_DAYS:
                results.extend(
                    _short_history_fallback_rows(
                        store_id=store_id,
                        product_id=product_id,
                        daily_sales=daily_sales,
                        history_days=history_days,
                        horizons=horizon_tuple,
                    )
                )
                continue

            try:
                raw_sarima = fit_predict_sarima(daily_sales, max_horizon)
                daily_predictions = _validate_daily_predictions(
                    raw_sarima,
                    expected_steps=max_horizon,
                    model_name="SARIMA",
                )
                model_used = "sarima"
                method_label = "SARIMA (fallback)"
                note = (
                    "Prophet failed for this series; fell back to SARIMA."
                    if prophet_error is not None
                    else "Forecast generated using SARIMA."
                )
            except Exception as sarima_error:
                raise ForecastingError(
                    f"Both Prophet and SARIMA failed for store '{store_id}', "
                    f"product '{product_id}'. Prophet error: {prophet_error}; "
                    f"SARIMA error: {sarima_error}"
                ) from sarima_error

        confidence = "low" if history_days < 90 else "medium"
        for horizon in horizon_tuple:
            horizon_total = round(
                max(0.0, float(daily_predictions[:horizon].sum())),
                2,
            )
            results.append(
                {
                    "store": store_id,
                    "product_id": product_id,
                    "horizon_days": horizon,
                    "forecast_units": horizon_total,
                    "method": method_label,
                    "model_used": model_used,
                    "history_days": history_days,
                    "confidence": confidence,
                    "note": note,
                }
            )

    return pd.DataFrame(results)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Forecast products in a supported sales CSV."
    )
    parser.add_argument(
        "csv_path",
        help="Path to a CSV with date, product_id, units_sold "
        "(optional store_id), or Kaggle-style columns.",
    )
    args = parser.parse_args()

    sales = load_sales_data(args.csv_path)
    forecasts = forecast_uploaded_sales(sales)

    OUTPUT_FILE.parent.mkdir(parents=True, exist_ok=True)
    forecasts.to_csv(OUTPUT_FILE, index=False)

    print("\nForecasts:")
    print(forecasts.to_string(index=False))
    print(f"\nSaved results to {OUTPUT_FILE}")


if __name__ == "__main__":
    main()
