import gc
import io
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pandas as pd

from src import storage
from src.agent_tools import build_inventory_tools
from src.data_loader import load_sales_data
from src.inventory import calculate_user_reorder_plan, load_inventory_data
from src.user_forecasting import (
    ForecastingError,
    HORIZONS,
    SARIMA_MIN_HISTORY_DAYS,
    fit_prophet_model,
    fit_predict_sarima,
    forecast_uploaded_sales,
    forecast_uploaded_sales_prophet_sarima,
)


REQUIRED_FORECAST_COLUMNS = [
    "store",
    "product_id",
    "horizon_days",
    "forecast_units",
    "method",
    "model_used",
    "history_days",
    "confidence",
    "note",
]


def _make_sales_df(days: int, store: str = "Store 1", item: str = "SKU-1") -> pd.DataFrame:
    dates = pd.date_range("2026-01-01", periods=days, freq="D")
    values = [float(10 + (i % 7) * 2) for i in range(days)]
    return pd.DataFrame(
        {
            "date": dates,
            "store": store,
            "item": item,
            "sales": values,
        }
    )


def _make_inventory_df(
    store: str = "Store 1",
    item: str = "SKU-1",
    on_hand: float = 20.0,
    lead_time_days: float = 5.0,
) -> pd.DataFrame:
    return pd.DataFrame(
        [
            {
                "store": store,
                "item": item,
                "on_hand": on_hand,
                "lead_time_days": lead_time_days,
                "service_level": 0.95,
                "target_days": 30,
                "on_order": 0,
                "backorders": 0,
                "_store_key": store,
                "_item_key": item,
            }
        ]
    )


class ForecastingRoutingTests(unittest.TestCase):
    def test_random_forest_success_does_not_call_sarima(self):
        sales = _make_sales_df(35)
        with patch("src.user_forecasting.fit_predict_sarima") as mock_sarima:
            forecasts = forecast_uploaded_sales(sales)

        mock_sarima.assert_not_called()
        for col in REQUIRED_FORECAST_COLUMNS:
            self.assertIn(col, forecasts.columns)
        self.assertEqual(forecasts["horizon_days"].tolist(), [7, 15, 30])
        self.assertTrue((forecasts["model_used"] == "random_forest").all())
        self.assertTrue(
            (forecasts["method"] == "Kaggle-trained Random Forest").all()
        )

    def test_prophet_success_sets_model_used_prophet(self):
        sales = _make_sales_df(35)
        daily_preds = np.full(30, 4.0)

        with (
            patch(
                "src.user_forecasting.fit_predict_prophet",
                return_value=daily_preds,
            ) as mock_prophet,
            patch("src.user_forecasting.fit_predict_sarima") as mock_sarima,
        ):
            forecasts = forecast_uploaded_sales_prophet_sarima(sales)

        mock_prophet.assert_called_once()
        mock_sarima.assert_not_called()
        for col in REQUIRED_FORECAST_COLUMNS:
            self.assertIn(col, forecasts.columns)
        self.assertTrue((forecasts["model_used"] == "prophet").all())
        self.assertEqual(
            forecasts.set_index("horizon_days")["forecast_units"].to_dict(),
            {7: 28.0, 15: 60.0, 30: 120.0},
        )

    def test_pretrained_prophet_skips_retraining_on_upload(self):
        sales = _make_sales_df(35, store="Store 1", item="PRETRAINED-SKU")
        daily_series = pd.Series(
            sales["sales"].to_numpy(dtype=float),
            index=pd.DatetimeIndex(sales["date"], freq="D"),
        )
        trained_model = fit_prophet_model(daily_series)
        bundle = {
            ("Store 1", "PRETRAINED-SKU"): {
                "model_used": "prophet",
                "model": trained_model,
                "last_date": pd.Timestamp(daily_series.index.max()),
                "history_days": 35,
            }
        }

        with (
            patch(
                "src.user_forecasting._load_pretrained_prophet_sarima_bundle",
                return_value=bundle,
            ),
            patch("src.user_forecasting.fit_predict_prophet") as mock_fit_p,
            patch("src.user_forecasting.fit_predict_sarima") as mock_fit_s,
        ):
            forecasts = forecast_uploaded_sales_prophet_sarima(sales)

        mock_fit_p.assert_not_called()
        mock_fit_s.assert_not_called()
        self.assertTrue((forecasts["model_used"] == "prophet").all())
        self.assertTrue(
            (forecasts["method"] == "Prophet (pre-trained)").all()
        )

    def test_prophet_exception_falls_back_to_sarima(self):
        sales = _make_sales_df(35)
        sarima_preds = np.full(30, 3.5)

        with (
            patch(
                "src.user_forecasting.fit_predict_prophet",
                side_effect=RuntimeError("prophet fit error"),
            ) as mock_prophet,
            patch(
                "src.user_forecasting.fit_predict_sarima",
                return_value=sarima_preds,
            ) as mock_sarima,
        ):
            forecasts = forecast_uploaded_sales_prophet_sarima(sales)

        mock_prophet.assert_called_once()
        mock_sarima.assert_called_once()
        self.assertTrue((forecasts["model_used"] == "sarima").all())
        self.assertTrue((forecasts["method"] == "SARIMA (fallback)").all())
        self.assertEqual(
            forecasts.set_index("horizon_days")["forecast_units"].to_dict(),
            {7: 24.5, 15: 52.5, 30: 105.0},
        )

    def test_prophet_non_finite_output_falls_back_to_sarima(self):
        sales = _make_sales_df(35)
        invalid_prophet = np.array([1.0] * 29 + [np.nan])
        sarima_preds = np.full(30, 2.0)

        with (
            patch(
                "src.user_forecasting.fit_predict_prophet",
                return_value=invalid_prophet,
            ),
            patch(
                "src.user_forecasting.fit_predict_sarima",
                return_value=sarima_preds,
            ) as mock_sarima,
        ):
            forecasts = forecast_uploaded_sales_prophet_sarima(sales)

        mock_sarima.assert_called_once()
        self.assertTrue((forecasts["model_used"] == "sarima").all())

    def test_both_prophet_and_sarima_failing_raises_controlled_error(self):
        sales = _make_sales_df(35)

        with (
            patch(
                "src.user_forecasting.fit_predict_prophet",
                side_effect=RuntimeError("prophet failed"),
            ),
            patch(
                "src.user_forecasting.fit_predict_sarima",
                side_effect=RuntimeError("sarima failed"),
            ),
        ):
            with self.assertRaises(ForecastingError):
                forecast_uploaded_sales_prophet_sarima(sales)

    def test_insufficient_history_uses_average_fallback_not_sarima(self):
        sales = _make_sales_df(5)

        with (
            patch("src.user_forecasting.fit_predict_prophet") as mock_prophet,
            patch("src.user_forecasting.fit_predict_sarima") as mock_sarima,
        ):
            ps_forecasts = forecast_uploaded_sales_prophet_sarima(sales)
            rf_forecasts = forecast_uploaded_sales(sales)

        mock_prophet.assert_not_called()
        mock_sarima.assert_not_called()
        for df in (ps_forecasts, rf_forecasts):
            self.assertTrue((df["method"] == "5-day average fallback").all())
            self.assertTrue(
                (df["model_used"] == "5-day average fallback").all()
            )
            self.assertFalse((df["model_used"] == "sarima").any())
            self.assertTrue((df["confidence"] == "low").all())

    def test_sarima_minimum_history_boundary(self):
        below_boundary = _make_sales_df(SARIMA_MIN_HISTORY_DAYS - 1)
        at_boundary = _make_sales_df(SARIMA_MIN_HISTORY_DAYS)

        with (
            patch("src.user_forecasting.fit_predict_prophet") as mock_prophet,
            patch("src.user_forecasting.fit_predict_sarima") as mock_sarima,
        ):
            short_df = forecast_uploaded_sales_prophet_sarima(below_boundary)

        mock_prophet.assert_not_called()
        mock_sarima.assert_not_called()
        self.assertTrue((short_df["model_used"] == "7-day average fallback").all())

        # Direct SARIMA call below minimum history raises ValueError.
        series_below = pd.Series(
            np.arange(SARIMA_MIN_HISTORY_DAYS - 1, dtype=float),
            index=pd.date_range(
                "2026-01-01", periods=SARIMA_MIN_HISTORY_DAYS - 1, freq="D"
            ),
        )
        with self.assertRaises(ValueError):
            fit_predict_sarima(series_below, 7)

        # Exactly SARIMA_MIN_HISTORY_DAYS allows SARIMA fallback to run.
        with (
            patch(
                "src.user_forecasting.fit_predict_prophet",
                side_effect=RuntimeError("prophet fail"),
            ),
            patch(
                "src.user_forecasting.fit_predict_sarima",
                return_value=np.full(30, 5.0),
            ) as mock_sarima_ok,
        ):
            boundary_df = forecast_uploaded_sales_prophet_sarima(at_boundary)

        mock_sarima_ok.assert_called_once()
        self.assertTrue((boundary_df["model_used"] == "sarima").all())

    def test_horizon_boundary_validation(self):
        sales = _make_sales_df(35)
        for bad_horizons in [(), (0,), (-7,), (10,), (7, 60)]:
            with self.assertRaises(ValueError):
                forecast_uploaded_sales_prophet_sarima(
                    sales, horizons=bad_horizons
                )
            with self.assertRaises(ValueError):
                forecast_uploaded_sales(sales, horizons=bad_horizons)

        with patch(
            "src.user_forecasting.fit_predict_prophet",
            return_value=np.full(7, 2.0),
        ):
            subset = forecast_uploaded_sales_prophet_sarima(sales, horizons=(7,))
        self.assertEqual(subset["horizon_days"].tolist(), [7])
        self.assertEqual(subset["forecast_units"].tolist(), [14.0])

    def test_invalid_inputs_fail_validation_before_models_run(self):
        invalid_frames = [
            pd.DataFrame(),
            pd.DataFrame({"date": ["2026-01-01"], "store": ["S1"], "item": ["P1"]}),
            pd.DataFrame(
                {
                    "date": ["not-a-date"],
                    "store": ["S1"],
                    "item": ["P1"],
                    "sales": [10],
                }
            ),
            pd.DataFrame(
                {
                    "date": ["2026-01-01"],
                    "store": ["S1"],
                    "item": ["P1"],
                    "sales": [-5],
                }
            ),
            pd.DataFrame(
                {
                    "date": ["2026-01-01"],
                    "store": ["S1"],
                    "item": ["P1"],
                    "sales": [np.inf],
                }
            ),
            pd.DataFrame(
                {
                    "date": ["2026-01-01"],
                    "store": ["S1"],
                    "item": ["   "],
                    "sales": [10],
                }
            ),
        ]

        with (
            patch("src.user_forecasting.fit_predict_prophet") as mock_prophet,
            patch("src.user_forecasting.fit_predict_sarima") as mock_sarima,
            patch("src.user_forecasting.joblib.load") as mock_joblib,
        ):
            for bad_df in invalid_frames:
                with self.assertRaises(ValueError):
                    forecast_uploaded_sales_prophet_sarima(bad_df)
                with self.assertRaises(ValueError):
                    forecast_uploaded_sales(bad_df)

        mock_prophet.assert_not_called()
        mock_sarima.assert_not_called()
        mock_joblib.assert_not_called()


class IntegrationAndAppWorkflowTests(unittest.TestCase):
    def test_end_to_end_forecast_to_reorder_and_tools_all_models(self):
        # Local real integration test across RF, real Prophet, and real SARIMA fallback.
        sales = _make_sales_df(35, store="Store 1", item="TEA-100BAGS")
        inventory = _make_inventory_df(
            store="Store 1",
            item="TEA-100BAGS",
            on_hand=15.0,
            lead_time_days=5.0,
        )

        # 1. Random Forest path
        rf_forecasts = forecast_uploaded_sales(sales)
        rf_plan = calculate_user_reorder_plan(sales, rf_forecasts, inventory)
        self.assertEqual(rf_plan.loc[0, "model_used"], "random_forest")
        self.assertGreater(rf_plan.loc[0, "reorder_point"], 0)

        # 2. Real Prophet path
        prophet_forecasts = forecast_uploaded_sales_prophet_sarima(sales)
        prophet_plan = calculate_user_reorder_plan(
            sales, prophet_forecasts, inventory
        )
        self.assertEqual(prophet_plan.loc[0, "model_used"], "prophet")
        self.assertEqual(
            prophet_forecasts["horizon_days"].tolist(), list(HORIZONS)
        )

        # 3. Prophet failure -> Real SARIMA path
        with patch(
            "src.user_forecasting.fit_predict_prophet",
            side_effect=RuntimeError("simulated prophet failure"),
        ):
            sarima_forecasts = forecast_uploaded_sales_prophet_sarima(sales)
        sarima_plan = calculate_user_reorder_plan(
            sales, sarima_forecasts, inventory
        )
        self.assertEqual(sarima_plan.loc[0, "model_used"], "sarima")
        self.assertGreater(sarima_plan.loc[0, "forecast_30_day_units"], 0)

        # Verify tool outputs carry model_used without live Gemini calls.
        tools = {
            t.name: t for t in build_inventory_tools(sarima_plan, sarima_forecasts)
        }
        forecast_tool_json = json.loads(
            tools["demand_forecast"].invoke(
                {"product_id": "TEA-100BAGS", "horizon_days": 30}
            )
        )
        self.assertEqual(forecast_tool_json[0]["model_used"], "sarima")
        lookup_tool_json = json.loads(
            tools["inventory_lookup"].invoke({"product_id": "TEA-100BAGS"})
        )
        self.assertEqual(lookup_tool_json[0]["model_used"], "sarima")
        policy_result = tools["policy_search"].invoke({"query": "manager review"})
        self.assertIn("manager", policy_result.casefold())

        # Verify CSV exports preserve all required fields including model_used.
        exported_forecasts = pd.read_csv(
            io.StringIO(sarima_forecasts.to_csv(index=False))
        )
        for col in REQUIRED_FORECAST_COLUMNS:
            self.assertIn(col, exported_forecasts.columns)

    def test_csv_uploads_and_sqlite_approvals_in_temp_db(self):
        sales_csv = io.StringIO(
            "date,product_id,units_sold\n"
            "2026-01-01,COFFEE-250G,12\n"
            "2026-01-02,COFFEE-250G,15\n"
        )
        inventory_csv = io.StringIO(
            "product_id,on_hand,lead_time_days\n"
            "COFFEE-250G,5,5\n"
        )

        sales = load_sales_data(sales_csv)
        inventory = load_inventory_data(inventory_csv)
        forecasts = forecast_uploaded_sales_prophet_sarima(sales)
        plan = calculate_user_reorder_plan(sales, forecasts, inventory)

        self.assertEqual(plan.loc[0, "model_used"], "2-day average fallback")
        self.assertTrue(plan.loc[0, "suggested_order_qty"] > 0)

        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmpdir:
            temp_db = Path(tmpdir) / "test_inventory.sqlite3"
            with patch.object(storage, "DATABASE_FILE", temp_db):
                storage.save_recommendation_snapshot("run-1", plan)
                storage.record_approval(
                    run_id="run-1",
                    store_id="Store 1",
                    product_id="COFFEE-250G",
                    decision="approved",
                    suggested_order_qty=int(plan.loc[0, "suggested_order_qty"]),
                )
                latest = storage.get_latest_approval(
                    "run-1", "Store 1", "COFFEE-250G"
                )
            gc.collect()

        self.assertIsNotNone(latest)
        self.assertEqual(latest["decision"], "approved")

    def test_dummy_demo_csv_triggers_real_prophet_failure_and_sarima_takeover(self):
        root = Path(__file__).resolve().parent.parent
        dummy_sales_path = root / "data/raw/dummy_sales_prophet_sarima_demo.csv"
        inv_path = root / "data/processed/inventory_scenario.csv"
        if not dummy_sales_path.exists() or not inv_path.exists():
            self.skipTest("Local demo CSV files are not present.")

        dummy_sales = load_sales_data(dummy_sales_path)
        inv = load_inventory_data(inv_path)
        forecasts = forecast_uploaded_sales_prophet_sarima(dummy_sales)
        plan = calculate_user_reorder_plan(dummy_sales, forecasts, inv)

        model_counts = plan["model_used"].value_counts().to_dict()
        self.assertEqual(model_counts.get("prophet"), 35)
        self.assertEqual(model_counts.get("sarima"), 10)
        self.assertEqual(model_counts.get("7-day average fallback"), 5)

        confidence_counts = plan["forecast_confidence"].value_counts().to_dict()
        self.assertEqual(confidence_counts.get("medium"), 23)
        self.assertEqual(confidence_counts.get("low"), 27)

        sarima_rows = plan[plan["model_used"] == "sarima"]
        self.assertTrue(
            (sarima_rows["forecast_method"] == "SARIMA (fallback)").all()
        )
        self.assertTrue(
            sarima_rows["note"]
            .str.contains("Prophet failed", case=False)
            .all()
        )

    def test_streamlit_app_renders_both_model_tabs_without_errors(self):
        from streamlit.testing.v1 import AppTest

        app_path = str(Path(__file__).resolve().parent.parent / "app.py")
        at = AppTest.from_file(app_path, default_timeout=30)
        at.run()
        self.assertFalse(at.exception)
        self.assertTrue(
            any("Upload both CSVs" in info.value for info in at.info)
        )

        # Populate session_state as produced after upload + Analyze inventory.
        sales = _make_sales_df(35, store="Store 1", item="TEA-100BAGS")
        inventory = _make_inventory_df(
            store="Store 1",
            item="TEA-100BAGS",
            on_hand=10.0,
            lead_time_days=5.0,
        )
        rf_forecasts = forecast_uploaded_sales(sales)
        rf_plan = calculate_user_reorder_plan(sales, rf_forecasts, inventory)
        with patch(
            "src.user_forecasting.fit_predict_prophet",
            return_value=np.full(30, 3.0),
        ):
            ps_forecasts = forecast_uploaded_sales_prophet_sarima(sales)
        ps_plan = calculate_user_reorder_plan(sales, ps_forecasts, inventory)

        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmpdir:
            temp_db = Path(tmpdir) / "ui_test.sqlite3"
            with patch.object(storage, "DATABASE_FILE", temp_db):
                at.session_state["analysis_sales"] = sales
                at.session_state["analysis_inventory"] = inventory
                at.session_state["model_runs"] = {
                    "random_forest": {
                        "forecasts": rf_forecasts,
                        "plan": rf_plan,
                        "run_id": "rf-run-1",
                        "agent_thread_id": "rf-thread-1",
                        "agent_messages": [],
                        "error": None,
                    },
                    "prophet_sarima": {
                        "forecasts": ps_forecasts,
                        "plan": ps_plan,
                        "run_id": "ps-run-1",
                        "agent_thread_id": "ps-thread-1",
                        "agent_messages": [],
                        "error": None,
                    },
                }
                at.run()
                self.assertFalse(at.exception)
                tab_labels = [tab.label for tab in at.tabs]
                self.assertIn("Random Forest", tab_labels)
                self.assertIn("Prophet + SARIMA", tab_labels)

                # Verify chat inputs exist separately for both model tabs.
                chat_keys = {ci.key for ci in at.chat_input}
                self.assertIn("random_forest_chat_input", chat_keys)
                self.assertIn("prophet_sarima_chat_input", chat_keys)

                # Verify approval button works in Prophet + SARIMA tab without collision.
                ps_approve_buttons = [
                    btn
                    for btn in at.button
                    if btn.key == "prophet_sarima_approve_Store_1_TEA-100BAGS"
                ]
                self.assertEqual(len(ps_approve_buttons), 1)
                ps_approve_buttons[0].click().run()
                self.assertFalse(at.exception)
                latest = storage.get_latest_approval(
                    "ps-run-1", "Store 1", "TEA-100BAGS"
                )
                self.assertIsNotNone(latest)
                self.assertEqual(latest["decision"], "approved")

                # Verify controlled error rendering when Prophet + SARIMA fails.
                at.session_state["model_runs"]["prophet_sarima"] = {
                    "error": "Prophet + SARIMA forecasting could not complete for this upload: test failure"
                }
                at.run()
                self.assertFalse(at.exception)
                self.assertTrue(
                    any("test failure" in err.value for err in at.error)
                )
            gc.collect()


if __name__ == "__main__":
    unittest.main()
