"""End-to-end training, pre-test tuning, rolling 28-day evaluation, and explanation validation."""

from __future__ import annotations

import json
import pickle
import time
from pathlib import Path

import numpy as np
import polars as pl

from src.data import (
    BASIC_OPERATIONAL_FEATURES,
    FORECAST_SCENARIO_FEATURES,
    OPERATIONAL_FEATURES,
    ORACLE_WEATHER_FEATURES,
    TEST_START_DATE,
    VAL_FOLDS,
    compute_metrics,
    load_prepared_data,
)
from src.explainer import (
    CONTROLLABLE_DRIVERS,
    compute_group_counterfactuals_24h,
    compute_pretest_stats,
    get_comparable_days,
    get_typical_feature_matrix,
    run_counterfactual_check,
)
from src.models import HistGBDTRegressor, SameHourLastWeekBaseline, SeasonalARModel


def evaluate_gbdt_cv(
    df: pl.DataFrame,
    features: list[str],
    window_days: int | None,
    max_depth: int,
    n_estimators: int,
    learning_rate: float,
    l2_reg: float,
) -> dict[str, float]:
    """Evaluate a HistGBDT configuration on the pre-test rolling validation folds."""
    t0 = time.perf_counter()
    y_true_all: list[float] = []
    y_pred_all: list[float] = []
    for vs, ve in VAL_FOLDS:
        tr = df.filter((pl.col("dteday") < vs) & pl.col("same_hr_4wk_mean").is_not_null())
        if window_days is not None:
            tr = tr.tail(window_days * 24)
        va = df.filter((pl.col("dteday") >= vs) & (pl.col("dteday") <= ve) & pl.col("was_observed"))
        model = HistGBDTRegressor(
            n_estimators=n_estimators,
            learning_rate=learning_rate,
            max_depth=max_depth,
            min_samples_leaf=20,
            l2_reg=l2_reg,
            max_bins=64,
            subsample=0.85,
            seed=42,
        )
        model.fit(tr.select(features).to_numpy(), tr["cnt"].to_numpy())
        preds = model.predict(va.select(features).to_numpy())
        y_true_all.extend(va["cnt"].to_numpy().tolist())
        y_pred_all.extend(preds.tolist())
    dt = time.perf_counter() - t0
    m = compute_metrics(y_true_all, y_pred_all)
    m["runtime_sec"] = float(dt)
    return m


def evaluate_sar_cv(
    df: pl.DataFrame,
    hist_days: int,
    ar_lags: tuple[int, ...],
) -> dict[str, float]:
    """Evaluate a Seasonal AR configuration on pre-test rolling validation folds."""
    t0 = time.perf_counter()
    cnt_all = df["cnt"].to_numpy()
    dteday_all = df["dteday"].to_numpy()
    obs_all = df["was_observed"].to_numpy()

    y_true_all: list[float] = []
    y_pred_all: list[float] = []
    for vs, ve in VAL_FOLDS:
        pre_idx = int(np.where(dteday_all == vs)[0][0])
        y_tr = cnt_all[pre_idx - hist_days * 24 : pre_idx]
        sar = SeasonalARModel(ar_lags=ar_lags).fit(y_tr)
        val_days = sorted(
            df.filter((pl.col("dteday") >= vs) & (pl.col("dteday") <= ve))["dteday"].unique().to_list()
        )
        for d in val_days:
            day_idx = np.where(dteday_all == d)[0]
            first_i = int(day_idx[0])
            fc = sar.forecast_24h(cnt_all[:first_i])
            mask = obs_all[day_idx]
            y_true_all.extend(cnt_all[day_idx][mask].tolist())
            y_pred_all.extend(fc[mask].tolist())
    dt = time.perf_counter() - t0
    m = compute_metrics(y_true_all, y_pred_all)
    m["runtime_sec"] = float(dt)
    return m


def evaluate_gbdt_test(df: pl.DataFrame, features: list[str]) -> tuple[HistGBDTRegressor, dict[str, float], float]:
    """Train strictly on < TEST_START_DATE and run rolling 24h forecasts across the 28 test days."""
    t0 = time.perf_counter()
    train_df = df.filter((pl.col("dteday") < TEST_START_DATE) & pl.col("same_hr_4wk_mean").is_not_null())
    test_df = df.filter(pl.col("dteday") >= TEST_START_DATE).sort("dt")
    test_days = sorted(test_df["dteday"].unique().to_list())

    model = HistGBDTRegressor(
        n_estimators=250,
        learning_rate=0.06,
        max_depth=6,
        min_samples_leaf=20,
        l2_reg=2.0,
        max_bins=64,
        subsample=0.85,
        seed=42,
    )
    model.fit(train_df.select(features).to_numpy(), train_df["cnt"].to_numpy())
    obs_true: list[float] = []
    obs_pred: list[float] = []
    for d in test_days:
        day_df = test_df.filter(pl.col("dteday") == d).sort("hr")
        fc = model.predict(day_df.select(features).to_numpy())
        mask = day_df["was_observed"].to_numpy()
        obs_true.extend(day_df["cnt"].to_numpy()[mask].tolist())
        obs_pred.extend(fc[mask].tolist())
    dt = time.perf_counter() - t0
    return model, compute_metrics(obs_true, obs_pred), float(dt)


def main() -> None:
    total_t0 = time.perf_counter()
    print("Loading and preparing UCI Bike Sharing dataset...", flush=True)
    df = load_prepared_data("data")

    # 1. Pre-test tuning strictly before 2012-12-04
    print("Running pre-test rolling validation tuning...", flush=True)
    anchor = evaluate_gbdt_cv(df, OPERATIONAL_FEATURES, None, 6, 250, 0.06, 2.0)

    tuning_results = [
        {
            "setting": "Training Window (HistGBDT)",
            "variant": "Last 180 days",
            **evaluate_gbdt_cv(df, OPERATIONAL_FEATURES, 180, 6, 250, 0.06, 2.0),
            "selected": False,
        },
        {
            "setting": "Training Window (HistGBDT)",
            "variant": "Last 365 days",
            **evaluate_gbdt_cv(df, OPERATIONAL_FEATURES, 365, 6, 250, 0.06, 2.0),
            "selected": False,
        },
        {
            "setting": "Training Window (HistGBDT)",
            "variant": "All pre-test history (~22 mo)",
            **anchor,
            "selected": True,
        },
        {
            "setting": "Lag Features (HistGBDT)",
            "variant": "Basic lags (24h, 168h)",
            **evaluate_gbdt_cv(df, BASIC_OPERATIONAL_FEATURES, None, 6, 250, 0.06, 2.0),
            "selected": False,
        },
        {
            "setting": "Lag Features (HistGBDT)",
            "variant": "Extended lags (+48h, 336h, 4wk mean, recent level)",
            **anchor,
            "selected": True,
        },
        {
            "setting": "Model Depth & Trees (HistGBDT)",
            "variant": "Shallow (depth=4, trees=200)",
            **evaluate_gbdt_cv(df, OPERATIONAL_FEATURES, None, 4, 200, 0.06, 2.0),
            "selected": False,
        },
        {
            "setting": "Model Depth & Trees (HistGBDT)",
            "variant": "Balanced (depth=6, trees=250)",
            **anchor,
            "selected": True,
        },
        {
            "setting": "Model Depth & Trees (HistGBDT)",
            "variant": "Deep (depth=8, trees=300)",
            **evaluate_gbdt_cv(df, OPERATIONAL_FEATURES, None, 8, 300, 0.05, 5.0),
            "selected": False,
        },
        {
            "setting": "Seasonal AR Spec & History",
            "variant": "Daily-diff AR(1,2,24), 28d window (no MA terms)",
            **evaluate_sar_cv(df, 28, (1, 2, 24)),
            "selected": False,
        },
        {
            "setting": "Seasonal AR Spec & History",
            "variant": "Daily-diff AR(1,2,24), 42d window (no MA terms)",
            **evaluate_sar_cv(df, 42, (1, 2, 24)),
            "selected": False,
        },
        {
            "setting": "Seasonal AR Spec & History",
            "variant": "Daily-diff AR(1,2,24,168), 42d window (no MA terms)",
            **evaluate_sar_cv(df, 42, (1, 2, 24, 168)),
            "selected": False,
        },
        {
            "setting": "Seasonal AR Spec & History",
            "variant": "Daily-diff AR(1,2,24,168), 84d window (no MA terms)",
            **evaluate_sar_cv(df, 84, (1, 2, 24, 168)),
            "selected": True,
        },
    ]

    # Weather input legitimacy ablation (pre-test validation + comparison test benchmarks; only past-only is operational)
    print("Running weather-regime comparison ablation (past-only vs synthetic forecast scenario vs oracle)...", flush=True)
    _, fcst_test_metrics, fcst_test_dt = evaluate_gbdt_test(df, FORECAST_SCENARIO_FEATURES)
    _, oracle_test_metrics, oracle_test_dt = evaluate_gbdt_test(df, ORACLE_WEATHER_FEATURES)
    fcst_cv = evaluate_gbdt_cv(df, FORECAST_SCENARIO_FEATURES, None, 6, 250, 0.06, 2.0)
    oracle_cv = evaluate_gbdt_cv(df, ORACLE_WEATHER_FEATURES, None, 6, 250, 0.06, 2.0)

    # 2. Final rolling 24h evaluation on held-out 28-day test period (670 observed rows in hour.csv)
    print("Evaluating final models on 28-day held-out test set...", flush=True)
    test_df = df.filter(pl.col("dteday") >= TEST_START_DATE).sort("dt")
    test_obs = test_df.filter(pl.col("was_observed"))
    test_days = sorted(test_df["dteday"].unique().to_list())
    cnt_all = df["cnt"].to_numpy()
    dteday_all = df["dteday"].to_numpy()
    obs_all = df["was_observed"].to_numpy()

    # Model 1: Baseline (Same Hour Last Week)
    t0 = time.perf_counter()
    baseline = SameHourLastWeekBaseline()
    _ = baseline.predict_from_array(test_df["lag_168"].to_numpy())
    base_dt = time.perf_counter() - t0
    base_metrics = compute_metrics(
        test_obs["cnt"].to_numpy(),
        baseline.predict_from_array(test_obs["lag_168"].to_numpy()),
    )

    # Model 2: Classical Daily-Differenced Seasonal AR (1,2,24,168) — no MA terms
    t0 = time.perf_counter()
    pre_test_idx = int(np.where(dteday_all == TEST_START_DATE)[0][0])
    sar = SeasonalARModel(ar_lags=(1, 2, 24, 168)).fit(
        cnt_all[pre_test_idx - 84 * 24 : pre_test_idx]
    )
    sar_preds_24: dict[str, np.ndarray] = {}
    sar_obs_true: list[float] = []
    sar_obs_pred: list[float] = []
    for d in test_days:
        day_idx = np.where(dteday_all == d)[0]
        first_i = int(day_idx[0])
        fc = sar.forecast_24h(cnt_all[:first_i])
        sar_preds_24[d] = fc
        mask = obs_all[day_idx]
        sar_obs_true.extend(cnt_all[day_idx][mask].tolist())
        sar_obs_pred.extend(fc[mask].tolist())
    sar_dt = time.perf_counter() - t0
    sar_metrics = compute_metrics(sar_obs_true, sar_obs_pred)

    # Model 3: Operational HistGBDT (Strictly Past-Only Weather <= D-1 23:00, Zero Future Data)
    gbdt, gbdt_metrics, gbdt_dt = evaluate_gbdt_test(df, OPERATIONAL_FEATURES)

    mae_gain_pct = (1.0 - gbdt_metrics["mae"] / base_metrics["mae"]) * 100.0
    model_comparison = [
        {
            "model": "Same Hour Last Week (Baseline)",
            "category": "Simple Baseline",
            "mae": base_metrics["mae"],
            "rmse": base_metrics["rmse"],
            "runtime_sec": float(base_dt),
            "selected": False,
            "notes": "Copies observed demand from 168 hours prior; ignores weather shifts and public holidays.",
        },
        {
            "model": "Seasonal AR: (1-B^24) AR(1,2,24,168)",
            "category": "Classical Time-Series (AR, no MA terms)",
            "mae": sar_metrics["mae"],
            "rmse": sar_metrics["rmse"],
            "runtime_sec": float(sar_dt),
            "selected": False,
            "notes": "Daily-differenced CLS autoregressive model with 84-day fit window; omits moving-average terms and weather/holiday features.",
        },
        {
            "model": "HistGBDT (Calendar + Lags + Past-Only Weather <= D-1 23:00)",
            "category": "Feature-Based Gradient Boosting",
            "mae": gbdt_metrics["mae"],
            "rmse": gbdt_metrics["rmse"],
            "runtime_sec": float(gbdt_dt),
            "selected": True,
            "notes": f"Selected operational model (-{mae_gain_pct:.1f}% MAE vs. baseline) using zero day-D weather; trained & rolled in {gbdt_dt:.2f}s on CPU.",
        },
    ]

    weather_ablation = [
        {
            "regime": "Strict past-only weather (<= D-1 23:00 observed; deployed in app)",
            "val_mae": anchor["mae"],
            "val_rmse": anchor["rmse"],
            "test_mae": gbdt_metrics["mae"],
            "test_rmse": gbdt_metrics["rmse"],
            "used": True,
        },
        {
            "regime": "Simulated 6h-block forecast scenario (synthetic proxy; comparison only)",
            "val_mae": fcst_cv["mae"],
            "val_rmse": fcst_cv["rmse"],
            "test_mae": fcst_test_metrics["mae"],
            "test_rmse": fcst_test_metrics["rmse"],
            "used": False,
        },
        {
            "regime": "Oracle actual hourly weather (leaky upper bound; comparison only, NEVER deployed)",
            "val_mae": oracle_cv["mae"],
            "val_rmse": oracle_cv["rmse"],
            "test_mae": oracle_test_metrics["mae"],
            "test_rmse": oracle_test_metrics["rmse"],
            "used": False,
        },
    ]

    # 3. Precompute exact TreeSHAP for all 28 test days (within-day schedule baseline + additivity audit)
    print("Computing exact TreeSHAP and running 168 counterfactual checks across all 28 test days...", flush=True)
    X_test = test_df.select(OPERATIONAL_FEATURES).to_numpy()
    raw_test = gbdt.predict_raw(X_test)
    bv_test, phi_test = gbdt.tree_shap(X_test)
    shap_additivity_err = float(np.max(np.abs(bv_test + phi_test.sum(axis=1) - raw_test)))
    pred_test = np.clip(raw_test, 0.0, None)

    precomputed_shap: dict[str, np.ndarray] = {}
    precomputed_pred: dict[str, np.ndarray] = {}
    for idx, d in enumerate(test_days):
        sl = slice(idx * 24, (idx + 1) * 24)
        precomputed_shap[d] = phi_test[sl]
        precomputed_pred[d] = pred_test[sl]

    # 4. Exhaustive counterfactual validation across ALL 28 test days x 6 controllable drivers = 168 checks
    agree_all = 0
    total_all = 0
    max_mag_diff = 0.0
    claimed_all: list[float] = []
    actual_all: list[float] = []
    cf_rows: list[dict] = []

    for d in test_days:
        day_df = test_df.filter(pl.col("dteday") == d).sort("hr")
        comp_days = get_comparable_days(df, d, n_days=12)
        X_day = day_df.select(OPERATIONAL_FEATURES).to_numpy()
        X_typ = get_typical_feature_matrix(df, comp_days, OPERATIONAL_FEATURES)
        pred_day, _, group_effects = compute_group_counterfactuals_24h(X_day, X_typ, gbdt, OPERATIONAL_FEATURES)
        for drv in CONTROLLABLE_DRIVERS:
            claimed = float(group_effects[drv].sum())
            res = run_counterfactual_check(
                dteday_str=d,
                driver_group=drv,
                model_choice="HistGBDT",
                df=df,
                gbdt_model=gbdt,
                comp_days=comp_days,
                claimed_delta=claimed,
                orig_pred_24=pred_day,
            )
            total_all += 1
            if res["direction_match"]:
                agree_all += 1
            max_mag_diff = max(max_mag_diff, abs(res["claimed_effect"] - res["actual_model_effect"]))
            claimed_all.append(res["claimed_effect"])
            actual_all.append(res["actual_model_effect"])
            cf_rows.append({"dteday": d, **res})

    corr = float(np.corrcoef(claimed_all, actual_all)[0, 1]) if len(claimed_all) > 1 else 1.0
    faithfulness_summary = {
        "shap_max_additivity_error": shap_additivity_err,
        "tested_cases": total_all,
        "directional_agreements": agree_all,
        "directional_agreement_pct": float(100.0 * agree_all / max(1, total_all)),
        "max_magnitude_discrepancy": float(max_mag_diff),
        "pearson_correlation": corr,
    }

    pretest_stats = compute_pretest_stats(df)

    artifacts_dir = Path("artifacts")
    artifacts_dir.mkdir(parents=True, exist_ok=True)
    bundle = {
        "gbdt_model": gbdt,
        "sar_model": sar,
        "pretest_stats": pretest_stats,
        "precomputed_shap": precomputed_shap,
        "precomputed_pred": precomputed_pred,
        "sar_preds_24": sar_preds_24,
        "baseline_metrics": base_metrics,
        "gbdt_metrics": gbdt_metrics,
        "sar_metrics": sar_metrics,
        "model_comparison": model_comparison,
        "tuning_results": tuning_results,
        "weather_ablation": weather_ablation,
        "faithfulness_summary": faithfulness_summary,
        "cf_rows": cf_rows,
        "test_days": test_days,
    }
    with open(artifacts_dir / "model_bundle.pkl", "wb") as f:
        pickle.dump(bundle, f)

    summary_json = {
        "evaluation_rows_note": "Test MAE and RMSE are evaluated on the 670 recorded hourly rows in data/hour.csv across the 28-day test period (2012-12-04 to 2012-12-31).",
        "model_comparison": model_comparison,
        "tuning_results": tuning_results,
        "weather_ablation": weather_ablation,
        "faithfulness_summary": faithfulness_summary,
        "total_pipeline_runtime_sec": float(time.perf_counter() - total_t0),
    }
    with open(artifacts_dir / "evaluation_summary.json", "w", encoding="utf-8") as f:
        json.dump(summary_json, f, indent=2)

    print("\n=== Model Comparison (28-day held-out test, 670 observed hours) ===")
    for row in model_comparison:
        print(
            f"  {row['model']:58s} | MAE={row['mae']:.2f} | RMSE={row['rmse']:.2f} | Time={row['runtime_sec']:.3f}s"
        )
    print(f"\nTreeSHAP max additivity error: {shap_additivity_err:.2e}")
    print(
        f"Counterfactual faithfulness: {agree_all}/{total_all} ({faithfulness_summary['directional_agreement_pct']:.1f}%) "
        f"directional agreement, max magnitude diff={max_mag_diff:.2e}, r={corr:.4f}"
    )
    print(f"Total pipeline runtime: {summary_json['total_pipeline_runtime_sec']:.2f}s")


if __name__ == "__main__":
    main()
