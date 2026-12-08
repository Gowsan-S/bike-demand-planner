"""Bike Demand Planner — Daily Demand Forecast and Dispatch Guide."""

from __future__ import annotations

import datetime as dt
import json
import pickle
from pathlib import Path

import numpy as np
import polars as pl
import streamlit as st

from src.data import load_prepared_data
from src.explainer import (
    CONTROLLABLE_DRIVERS,
    WEEKDAY_NAMES,
    _assess_uncertainty,
    explain_day,
    get_comparable_days,
    run_counterfactual_check,
)
from src.ui import (
    PAGES,
    inject_theme_css,
    render_daily_forecast_page,
    render_explainability_page,
    render_model_performance_page,
    render_sidebar_navigation,
    render_top_bar,
    render_validation_page,
)

BUNDLE_PATH = Path("artifacts/model_bundle.pkl")
SUMMARY_PATH = Path("artifacts/evaluation_summary.json")

st.set_page_config(
    page_title="Bike Demand Planner — Rolling Forecast & Crew Guide",
    layout="wide",
    initial_sidebar_state="expanded",
)
inject_theme_css()


@st.cache_resource
def load_bundle_and_data() -> tuple[dict, pl.DataFrame, dict]:
    if not BUNDLE_PATH.exists():
        raise FileNotFoundError(
            "Forecast files were not found at `artifacts/model_bundle.pkl`. Please run `python run_pipeline.py` first."
        )
    with open(BUNDLE_PATH, "rb") as f:
        bundle = pickle.load(f)
    eval_summary: dict = {}
    if SUMMARY_PATH.exists():
        with open(SUMMARY_PATH, "r", encoding="utf-8") as f:
            eval_summary = json.load(f)
    df = load_prepared_data("data")
    return bundle, df, eval_summary


def main() -> None:
    try:
        with st.spinner("Loading bike-share forecasts and recent station history..."):
            bundle, df, eval_summary = load_bundle_and_data()
    except FileNotFoundError as exc:
        st.error(str(exc))
        st.stop()

    test_days: list[str] = bundle.get("test_days", [])
    if not test_days:
        st.info("No forecast review dates were found in the loaded files.")
        st.stop()

    min_d = dt.date.fromisoformat(test_days[0])
    max_d = dt.date.fromisoformat(test_days[-1])
    default_d = dt.date(2012, 12, 18) if min_d <= dt.date(2012, 12, 18) <= max_d else min_d

    active_page, selected_date, model_option = render_sidebar_navigation(
        min_d=min_d,
        max_d=max_d,
        default_d=default_d,
    )

    dteday_str = selected_date.isoformat()
    model_key = "Baseline" if "Last Week" in model_option else "HistGBDT"
    metrics = bundle["baseline_metrics"] if model_key == "Baseline" else bundle["gbdt_metrics"]

    day_df = df.filter(pl.col("dteday") == dteday_str).sort("hr")
    if day_df.height != 24:
        st.error(f"Expected 24 hourly rows for {dteday_str}, found {day_df.height}.")
        st.stop()

    exp: dict | None = None
    if active_page in {"Rolling Forecast", "Explanation"}:
        with st.spinner("Preparing tomorrow's hourly forecast and plain-language notes..."):
            exp = explain_day(
                dteday_str=dteday_str,
                model_choice=model_key,
                df=df,
                pretest_stats=bundle["pretest_stats"],
                gbdt_model=bundle["gbdt_model"],
                precomputed_shap=bundle["precomputed_shap"],
                precomputed_pred=bundle["precomputed_pred"],
            )
        weekday_name = exp["weekday_name"]
        low_confidence = bool(exp["low_confidence"])
    else:
        weekday_name = WEEKDAY_NAMES[int(day_df["weekday"][0])]
        low_confidence, _ = _assess_uncertainty(
            day_df, df, bundle["pretest_stats"], is_baseline=(model_key == "Baseline")
        )

    page_meta = {p[0]: p[1] for p in PAGES}
    render_top_bar(
        page_title=active_page,
        page_subtitle=page_meta.get(active_page, "Daily Bike Demand & Dispatch Guide"),
        dteday_str=dteday_str,
        weekday_name=weekday_name,
        model_key=model_key,
        low_confidence=low_confidence,
    )

    if active_page == "Rolling Forecast" and exp is not None:
        actual_24 = day_df["cnt"].to_numpy()
        pred_24 = exp["pred_24"]
        obs_mask = day_df["was_observed"].to_numpy()
        day_mae = float(np.mean(np.abs(actual_24[obs_mask] - pred_24[obs_mask])))
        render_daily_forecast_page(
            exp=exp,
            actual_24=actual_24,
            day_mae=day_mae,
            metrics=metrics,
            dteday_str=dteday_str,
            model_key=model_key,
            model_option=model_option,
        )
    elif active_page == "Model Comparison":
        render_model_performance_page(bundle)
    elif active_page == "Explanation" and exp is not None:
        render_explainability_page(
            exp=exp,
            dteday_str=dteday_str,
            model_key=model_key,
            df=df,
            bundle=bundle,
            controllable_drivers=CONTROLLABLE_DRIVERS,
            get_comparable_days_fn=get_comparable_days,
            run_counterfactual_fn=run_counterfactual_check,
        )
    elif active_page == "Safety & Accuracy Check":
        render_validation_page(
            bundle=bundle,
            df=df,
            model_key=model_key,
            explain_day_fn=explain_day,
            eval_summary=eval_summary,
        )


if __name__ == "__main__":
    main()
