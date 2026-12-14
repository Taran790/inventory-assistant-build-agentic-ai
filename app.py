import os
import uuid

from dotenv import load_dotenv

from src.agent_graph import ask_inventory_agent
from pathlib import Path

import pandas as pd
import plotly.express as px
import streamlit as st

from src.data_loader import load_sales_data
from src.inventory import (
    calculate_user_reorder_plan,
    load_inventory_data,
)
from src.user_forecasting import (
    forecast_uploaded_sales,
    forecast_uploaded_sales_prophet_sarima,
)

from src.storage import (
    get_latest_approval,
    record_approval,
    save_recommendation_snapshot,
)

load_dotenv()
st.set_page_config(
    page_title="GenAI Inventory Assistant",
    page_icon="📦",
    layout="wide",
)

st.markdown(
    """
    <style>
    /* Page background and content width */
    .stApp {
        background:
            radial-gradient(ellipse at 10% 0%, rgba(31, 111, 235, 0.14), transparent 35%),
            #0b1020;
        color: #e8eef8;
    }

    .block-container {
        max-width: 1480px;
        padding-top: 2rem;
        padding-bottom: 3rem;
    }

    /* Main title */
    h1 {
        color: #f5f8ff;
        letter-spacing: -0.04em;
        font-weight: 750;
    }

    /* Headings */
    h2, h3 {
        color: #eaf1ff;
        letter-spacing: -0.02em;
    }

    /* Sidebar */
    section[data-testid="stSidebar"] {
        background: linear-gradient(180deg, #111a2b 0%, #101522 100%);
        border-right: 1px solid rgba(148, 163, 184, 0.16);
    }

    section[data-testid="stSidebar"] h2,
    section[data-testid="stSidebar"] h3 {
        color: #dbeafe;
    }

    /* KPI metric cards */
    div[data-testid="stMetric"] {
        background: linear-gradient(145deg, #18243a, #131c2c);
        border: 1px solid rgba(96, 165, 250, 0.24);
        border-radius: 16px;
        padding: 18px 20px;
        box-shadow: 0 8px 24px rgba(0, 0, 0, 0.18);
    }

    div[data-testid="stMetricLabel"] {
        color: #a9bddb;
        font-weight: 600;
    }

    div[data-testid="stMetricValue"] {
        color: #f8fbff;
        font-weight: 750;
    }

    /* Tabs */
    button[data-baseweb="tab"] {
        color: #aebbd0;
        font-weight: 600;
    }

    button[data-baseweb="tab"][aria-selected="true"] {
        color: #67e8f9;
    }

    div[data-baseweb="tab-highlight"] {
        background-color: #22d3ee;
    }

    /* Buttons */
    .stButton > button,
    .stDownloadButton > button {
        border-radius: 10px;
        border: 1px solid rgba(103, 232, 249, 0.42);
        background: linear-gradient(135deg, #0891b2, #2563eb);
        color: white;
        font-weight: 650;
        transition: transform 120ms ease, filter 120ms ease;
    }

    .stButton > button:hover,
    .stDownloadButton > button:hover {
        color: white;
        border-color: #67e8f9;
        filter: brightness(1.12);
        transform: translateY(-1px);
    }

    /* Inputs and select boxes */
    div[data-baseweb="input"] > div,
    div[data-baseweb="select"] > div,
    div[data-testid="stFileUploader"] section {
        background-color: #151e2e;
        border-color: rgba(148, 163, 184, 0.30);
        border-radius: 10px;
    }

    /* Tables */
    div[data-testid="stDataFrame"],
    div[data-testid="stTable"] {
        border: 1px solid rgba(148, 163, 184, 0.22);
        border-radius: 12px;
        overflow: hidden;
    }

    /* Alerts and info panels */
    div[data-testid="stAlert"] {
        border-radius: 12px;
        border: 1px solid rgba(96, 165, 250, 0.25);
    }

    /* Chat message cards */
    div[data-testid="stChatMessage"] {
        background: #151e2e;
        border: 1px solid rgba(148, 163, 184, 0.16);
        border-radius: 14px;
        padding: 12px 16px;
        margin-bottom: 10px;
    }

    /* Mobile spacing */
    @media (max-width: 700px) {
        .block-container {
            padding-left: 1rem;
            padding-right: 1rem;
            padding-top: 1rem;
        }

        div[data-testid="stMetric"] {
            padding: 12px;
        }
    }
    </style>
    """,
    unsafe_allow_html=True,
)

st.title("📦 GenAI Inventory Assistant")
st.caption(
    "Upload sales and inventory CSVs to generate demand forecasts "
    "and reorder recommendations for human review."
)

st.sidebar.header("Input data")

sales_file = st.sidebar.file_uploader(
    "Sales history CSV",
    type=["csv"],
    help="Required: date, product_id, units_sold. Optional: store_id.",
)
inventory_file = st.sidebar.file_uploader(
    "Inventory CSV",
    type=["csv"],
    help=(
        "Required: product_id, on_hand, lead_time_days. "
        "Optional: store_id, service_level, target_days, "
        "on_order, backorders."
    ),
)

sales_source = sales_file
inventory_source = inventory_file

st.markdown(
    """
**Accepted sales columns:** `date, product_id, units_sold`

Optional: `store_id`. If there is only one store, omit it from both files.

**Accepted inventory columns:** `product_id, on_hand, lead_time_days`

Optional: `store_id, service_level, target_days, on_order, backorders`.

Product IDs must match between the two files. Missing calendar dates are
treated as zero sales by the forecasting workflow.
"""
)

run_analysis = st.sidebar.button(
    "Analyze inventory",
    type="primary",
    disabled=sales_file is None or inventory_file is None,
)

def _build_model_run_state(
    sales: pd.DataFrame,
    inventory: pd.DataFrame,
    forecaster,
) -> dict:
    """Run one forecasting path, compute its reorder plan, and save snapshot."""
    forecasts = forecaster(sales)
    plan = calculate_user_reorder_plan(
        sales=sales,
        forecasts=forecasts,
        inventory=inventory,
    )
    run_id = str(uuid.uuid4())
    save_recommendation_snapshot(run_id, plan)
    return {
        "forecasts": forecasts,
        "plan": plan,
        "run_id": run_id,
        "agent_thread_id": str(uuid.uuid4()),
        "agent_messages": [],
        "error": None,
    }


def _render_model_status_banner(model_key: str, plan: pd.DataFrame) -> None:
    """Display model-source and fallback status notices for the selected tab."""
    if model_key == "random_forest":
        if "note" in plan.columns and plan["note"].astype(str).str.contains(
            "Kaggle-trained|Short history",
            case=False,
            regex=True,
        ).any():
            st.warning(
                "Some forecasts use a short-history fallback or a model "
                "trained on Kaggle data. Review confidence and notes before "
                "acting."
            )
        return

    used_models = []
    if "model_used" in plan.columns:
        used_models = [
            str(value)
            for value in plan["model_used"].dropna().unique().tolist()
        ]

    if used_models:
        st.info(f"Forecast sources used: {', '.join(used_models)}.")

    has_sarima = "sarima" in used_models
    has_short_fallback = any("average fallback" in m for m in used_models)
    if has_sarima or has_short_fallback:
        st.warning(
            "Some products used the SARIMA fallback or the short-history "
            "average fallback. Review model_used, confidence, and notes "
            "before acting."
        )


def _render_model_dashboard(
    model_key: str,
    sales: pd.DataFrame,
    run_state: dict,
) -> None:
    """Render the dashboard views and assistant for one forecast model tab."""
    if run_state.get("error"):
        st.error(run_state["error"])
        return

    forecasts = run_state["forecasts"]
    plan = run_state["plan"]

    _render_model_status_banner(model_key, plan)

    urgent_count = int(
        plan["status"].isin(["Out of stock", "Reorder now"]).sum()
    )
    excess_count = int((plan["status"] == "Excess cover").sum())
    no_forecast_count = int(
        plan["status"].str.contains("No matching", na=False).sum()
    )
    total_30_day_forecast = forecasts.loc[
        forecasts["horizon_days"] == 30,
        "forecast_units",
    ].sum()

    kpi_columns = st.columns(4)
    kpi_columns[0].metric("Products", len(plan))
    kpi_columns[1].metric("Out of stock / reorder", urgent_count)
    kpi_columns[2].metric("Excess cover", excess_count)
    kpi_columns[3].metric(
        "Total 30-day forecast",
        f"{total_30_day_forecast:,.0f} units",
    )

    if no_forecast_count:
        st.error(
            f"{no_forecast_count} inventory row(s) did not match a sales "
            "forecast. Check the product and store IDs in both files."
        )

    overview_tab, forecast_tab, reorder_tab, data_tab, assistant_tab = st.tabs(
        [
            "Overview",
            "Demand forecasts",
            "Reorder recommendations",
            "Data",
            "Ask the assistant",
        ]
    )

    with overview_tab:
        left, right = st.columns(2)

        with left:
            st.subheader("Inventory status")
            status_counts = (
                plan["status"]
                .value_counts()
                .rename_axis("status")
                .reset_index(name="products")
            )
            fig = px.pie(
                status_counts,
                names="status",
                values="products",
                hole=0.4,
                color_discrete_sequence=[
                    "#38bdf8",
                    "#2563eb",
                    "#fb7185",
                    "#f59e0b",
                ],
            )

            fig.update_layout(
                template="plotly_dark",
                paper_bgcolor="rgba(0,0,0,0)",
                plot_bgcolor="rgba(0,0,0,0)",
                font=dict(color="#e8eef8"),
                margin=dict(l=20, r=20, t=20, b=20),
                legend=dict(title=""),
            )

            fig.update_traces(
                textposition="inside",
                textinfo="percent+label",
                marker=dict(line=dict(color="#111827", width=2)),
            )

            st.plotly_chart(
                fig,
                use_container_width=True,
                key=f"{model_key}_status_pie",
            )

        with right:
            st.subheader("Stock versus reorder point")
            if "reorder_point" in plan.columns:
                chart_data = (
                    plan.dropna(subset=["reorder_point"])
                    .sort_values("suggested_order_qty", ascending=False)
                    .head(20)
                )

                if not chart_data.empty:
                    fig = px.bar(
                        chart_data,
                        x="product_id",
                        y=["on_hand", "reorder_point"],
                        barmode="group",
                        labels={
                            "product_id": "Product",
                            "value": "Units",
                            "variable": "Measure",
                        },
                        color_discrete_sequence=["#22d3ee", "#f59e0b"],
                    )

                    fig.update_layout(
                        template="plotly_dark",
                        paper_bgcolor="rgba(0,0,0,0)",
                        plot_bgcolor="rgba(0,0,0,0)",
                        font=dict(color="#e8eef8"),
                        margin=dict(l=20, r=20, t=30, b=20),
                        legend=dict(title=""),
                    )

                    st.plotly_chart(
                        fig,
                        use_container_width=True,
                        key=f"{model_key}_stock_vs_rop",
                    )

    with forecast_tab:
        st.subheader("Demand forecast by product")

        product_options = (
            forecasts[["store", "product_id"]]
            .drop_duplicates()
            .to_dict("records")
        )

        if product_options:
            labels = {
                f"{row['store']} | {row['product_id']}": (
                    str(row["store"]),
                    str(row["product_id"]),
                )
                for row in product_options
            }

            chosen_label = st.selectbox(
                "Choose a store and product",
                list(labels.keys()),
                key=f"{model_key}_product_select",
            )
            chosen_store, chosen_product = labels[chosen_label]

            horizon = st.selectbox(
                "Forecast horizon",
                [7, 15, 30],
                index=1,
                format_func=lambda days: f"{days} days",
                key=f"{model_key}_horizon_select",
            )

            product_forecasts = forecasts[
                (forecasts["store"].astype(str) == chosen_store)
                & (forecasts["product_id"].astype(str) == chosen_product)
            ]

            selected_forecast = product_forecasts[
                product_forecasts["horizon_days"] == horizon
            ]

            if not selected_forecast.empty:
                forecast_row = selected_forecast.iloc[0]
                st.metric(
                    f"Predicted demand over {horizon} days",
                    f"{forecast_row['forecast_units']:.1f} units",
                )
                model_used_label = forecast_row.get(
                    "model_used",
                    forecast_row["method"],
                )
                st.caption(
                    f"Method: {forecast_row['method']} · "
                    f"Model: {model_used_label} · "
                    f"History: {forecast_row['history_days']} days · "
                    f"Confidence: {forecast_row['confidence']}"
                )
                st.info(forecast_row["note"])

            matching_sales = sales[
                (sales["store"].astype(str) == chosen_store)
                & (sales["item"].astype(str) == chosen_product)
            ]

            if not matching_sales.empty:
                history = (
                    matching_sales.groupby("date", as_index=False)["sales"]
                    .sum()
                    .sort_values("date")
                    .tail(120)
                )
                fig = px.line(
                    history,
                    x="date",
                    y="sales",
                    title="Recent recorded daily sales",
                    labels={"date": "Date", "sales": "Units sold"},
                )

                fig.update_layout(
                    template="plotly_dark",
                    paper_bgcolor="rgba(0,0,0,0)",
                    plot_bgcolor="rgba(0,0,0,0)",
                    font=dict(color="#e8eef8"),
                    margin=dict(l=20, r=20, t=55, b=20),
                    showlegend=False,
                )

                fig.update_traces(
                    line=dict(color="#22d3ee", width=3),
                    fill="tozeroy",
                    fillcolor="rgba(34, 211, 238, 0.12)",
                )

                st.plotly_chart(
                    fig,
                    use_container_width=True,
                    key=f"{model_key}_history_line",
                )

            st.subheader("All horizons for this product")
            st.dataframe(
                product_forecasts.sort_values("horizon_days"),
                use_container_width=True,
                hide_index=True,
            )

    with reorder_tab:
        st.subheader("Recommendations for human review")
        st.caption(
            "The assistant recommends quantities only. It does not create "
            "or submit purchase orders."
        )

        status_options = ["All"] + sorted(
            plan["status"].dropna().unique().tolist()
        )
        selected_status = st.selectbox(
            "Filter by status",
            status_options,
            key=f"{model_key}_status_filter",
        )

        visible_plan = plan.copy()
        if selected_status != "All":
            visible_plan = visible_plan[
                visible_plan["status"] == selected_status
            ]

        display_columns = [
            column
            for column in [
                "store",
                "product_id",
                "on_hand",
                "on_order",
                "backorders",
                "forecast_30_day_units",
                "lead_time_days",
                "safety_stock",
                "reorder_point",
                "suggested_order_qty",
                "days_of_cover",
                "status",
                "model_used",
                "forecast_confidence",
            ]
            if column in visible_plan.columns
        ]

        st.dataframe(
            visible_plan[display_columns],
            use_container_width=True,
            hide_index=True,
        )

        recommendations = visible_plan[
            visible_plan["suggested_order_qty"] > 0
        ]

        st.markdown("#### Manager decision")
        st.caption(
            "Approve or reject a recommendation for this demo run. "
            "This records the decision in SQLite; it does not place an order."
        )

        for row in recommendations.to_dict("records"):
            store_id = str(row.get("store", ""))
            product_id = str(row["product_id"])
            quantity = int(row["suggested_order_qty"])

            latest = get_latest_approval(
                run_state["run_id"],
                store_id,
                product_id,
            )

            row_key = f"{store_id}_{product_id}".replace(" ", "_")

            if latest:
                st.info(
                    f"{store_id} / {product_id}: **{latest['decision']}** "
                    f"by {latest['actor']} at {latest['decided_at']} "
                    f"(suggested quantity: {latest['suggested_order_qty']})"
                )
                continue

            st.write(
                f"{store_id} / {product_id}: "
                f"suggested quantity **{quantity}**"
            )

            approve_col, reject_col = st.columns(2)

            if approve_col.button(
                "Approve recommendation",
                key=f"{model_key}_approve_{row_key}",
            ):
                record_approval(
                    run_id=run_state["run_id"],
                    store_id=store_id,
                    product_id=product_id,
                    decision="approved",
                    suggested_order_qty=quantity,
                )
                st.rerun()

            if reject_col.button(
                "Reject recommendation",
                key=f"{model_key}_reject_{row_key}",
            ):
                record_approval(
                    run_id=run_state["run_id"],
                    store_id=store_id,
                    product_id=product_id,
                    decision="rejected",
                    suggested_order_qty=quantity,
                )
                st.rerun()

        st.download_button(
            "Download reorder plan",
            data=plan.to_csv(index=False).encode("utf-8"),
            file_name="user_reorder_plan.csv",
            mime="text/csv",
            key=f"{model_key}_download_plan",
        )

        st.download_button(
            "Download forecasts",
            data=forecasts.to_csv(index=False).encode("utf-8"),
            file_name="user_forecasts.csv",
            mime="text/csv",
            key=f"{model_key}_download_forecasts",
        )

    with data_tab:
        st.subheader("Uploaded inventory plan")
        st.dataframe(
            plan,
            use_container_width=True,
            hide_index=True,
        )

    with assistant_tab:
        st.subheader("Inventory assistant")
        st.caption(
            "The assistant uses inventory and forecast tools, plus the local "
            "inventory policy. When you ask a question, relevant tool results "
            "are sent to the Gemini API."
        )

        if st.button("Start a new chat", key=f"{model_key}_new_chat"):
            run_state["agent_thread_id"] = str(uuid.uuid4())
            run_state["agent_messages"] = []
            st.rerun()

        for message in run_state["agent_messages"]:
            with st.chat_message(message["role"]):
                st.markdown(message["content"])

        api_key_ready = bool(os.getenv("GEMINI_API_KEY"))

        if not api_key_ready:
            st.info(
                "Gemini is not configured. Check GEMINI_API_KEY in your "
                "project's .env file."
            )

        question = st.chat_input(
            "Ask about stock, forecasts, reorder risks, or policy…",
            disabled=not api_key_ready,
            key=f"{model_key}_chat_input",
        )

        if question:
            run_state["agent_messages"].append(
                {"role": "user", "content": question}
            )

            with st.chat_message("user"):
                st.markdown(question)

            with st.chat_message("assistant"):
                with st.spinner("Checking inventory data and policy…"):
                    try:
                        answer = ask_inventory_agent(
                            question=question,
                            plan=plan,
                            forecasts=forecasts,
                            thread_id=run_state["agent_thread_id"],
                        )
                    except Exception as error:
                        answer = f"Assistant error: {error}"

                st.markdown(answer)

            run_state["agent_messages"].append(
                {"role": "assistant", "content": answer}
            )


if run_analysis:
    try:
        sales = load_sales_data(sales_source)
        inventory = load_inventory_data(inventory_source)

        rf_state = _build_model_run_state(
            sales=sales,
            inventory=inventory,
            forecaster=forecast_uploaded_sales,
        )

        try:
            prophet_sarima_state = _build_model_run_state(
                sales=sales,
                inventory=inventory,
                forecaster=forecast_uploaded_sales_prophet_sarima,
            )
        except Exception as error:
            prophet_sarima_state = {
                "error": (
                    "Prophet + SARIMA forecasting could not complete for this "
                    f"upload: {error}"
                )
            }

        st.session_state["analysis_sales"] = sales
        st.session_state["analysis_inventory"] = inventory
        st.session_state["model_runs"] = {
            "random_forest": rf_state,
            "prophet_sarima": prophet_sarima_state,
        }

    except Exception as error:
        st.error(f"Could not analyze these files: {error}")

if "model_runs" not in st.session_state:
    st.info("Upload both CSVs, then select **Analyze inventory**.")
    st.stop()

sales = st.session_state["analysis_sales"]
model_runs = st.session_state["model_runs"]

rf_tab, prophet_sarima_tab = st.tabs(
    [
        "Random Forest",
        "Prophet + SARIMA",
    ]
)

with rf_tab:
    _render_model_dashboard(
        model_key="random_forest",
        sales=sales,
        run_state=model_runs["random_forest"],
    )

with prophet_sarima_tab:
    _render_model_dashboard(
        model_key="prophet_sarima",
        sales=sales,
        run_state=model_runs["prophet_sarima"],
    )