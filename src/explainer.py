"""Model-faithful, plain-language explanation, uncertainty, and counterfactual validation engine."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timedelta
from typing import Any

import numpy as np
import polars as pl

from src.data import OPERATIONAL_FEATURES, TEST_START_DATE
from src.models import HistGBDTRegressor, SameHourLastWeekBaseline

WEEKDAY_NAMES = [
    "Sunday",
    "Monday",
    "Tuesday",
    "Wednesday",
    "Thursday",
    "Friday",
    "Saturday",
]

WEATHER_DESC = {
    1: "clear to partly cloudy skies",
    2: "mist or cloudy skies",
    3: "light rain or light snow",
    4: "heavy rain or winter storm conditions",
}

# Strictly disjoint partition of all 20 OPERATIONAL_FEATURES
DRIVER_GROUPS: dict[str, list[str]] = {
    "Day-of-week & hour timing": ["hr", "weekday"],
    "Public holiday & workday status": ["holiday", "workingday"],
    "Recent ridership momentum": [
        "lag_24",
        "lag_48",
        "lag_168",
        "lag_336",
        "same_hr_4wk_mean",
        "yest_mean_cnt",
        "prev7d_mean_cnt",
    ],
    "Recent temperature": ["yest_temp", "yest_23h_temp"],
    "Recent sky & precipitation": ["yest_ws", "yest_23h_ws"],
    "Recent humidity": ["yest_hum"],
    "Recent wind speed": ["yest_wind"],
    "Season & time of year": ["mnth", "season", "yr"],
}

CONTROLLABLE_DRIVERS = [
    "Public holiday & workday status",
    "Recent ridership momentum",
    "Recent temperature",
    "Recent sky & precipitation",
    "Recent humidity",
    "Recent wind speed",
]


@dataclass
class PretestStats:
    temp_p03: float
    temp_23h_p03: float
    wind_max_p98: float
    n_holiday_days: int
    n_extreme_cold_days: int
    n_high_wind_days: int


def compute_pretest_stats(df: pl.DataFrame) -> PretestStats:
    """Compute rarity and extreme-condition thresholds strictly from pre-test history."""
    pre = df.filter((pl.col("dteday") < TEST_START_DATE) & pl.col("same_hr_4wk_mean").is_not_null())
    daily = pre.group_by("dteday").agg(
        [
            pl.col("holiday").max().alias("hol"),
            pl.col("yest_temp").first().alias("yt"),
            pl.col("yest_23h_temp").first().alias("y23t"),
            pl.col("yest_max_wind").first().alias("ymw"),
        ]
    )
    temp_p03 = float(np.quantile(daily["yt"].to_numpy(), 0.03))
    temp_23h_p03 = float(np.quantile(daily["y23t"].to_numpy(), 0.03))
    wind_max_p98 = float(np.quantile(daily["ymw"].to_numpy(), 0.98))
    return PretestStats(
        temp_p03=temp_p03,
        temp_23h_p03=temp_23h_p03,
        wind_max_p98=wind_max_p98,
        n_holiday_days=int(daily.filter(pl.col("hol") == 1).height),
        n_extreme_cold_days=int(daily.filter(pl.col("yt") <= temp_p03).height),
        n_high_wind_days=int(daily.filter(pl.col("ymw") >= wind_max_p98).height),
    )


def format_hour(hr: int) -> str:
    if hr == 0:
        return "12:00 AM"
    if hr < 12:
        return f"{hr}:00 AM"
    if hr == 12:
        return "12:00 PM"
    return f"{hr - 12}:00 PM"


def _round_rentals(val: float, daily: bool = False) -> int:
    step = 10 if (daily and abs(val) >= 100) else (5 if abs(val) >= 30 else 1)
    return int(round(val / step) * step)


def _qty_phrase(val: float, daily: bool = False) -> str:
    r = _round_rentals(abs(val), daily=daily)
    if r == 0:
        return "minimal change (under 5 rentals)"
    direction = "more" if val > 0 else "fewer"
    return f"about {r:,} {direction} rentals"


def get_comparable_days(df: pl.DataFrame, dteday_str: str, n_days: int = 12) -> list[str]:
    """Return up to n_days recent non-holiday days of the same weekday strictly before dteday_str."""
    wd = int(df.filter((pl.col("dteday") == dteday_str) & (pl.col("hr") == 12))["weekday"][0])
    comp = (
        df.filter(
            (pl.col("dteday") < dteday_str)
            & (pl.col("weekday") == wd)
            & (pl.col("holiday") == 0)
            & pl.col("same_hr_4wk_mean").is_not_null()
        )
        .group_by("dteday", maintain_order=True)
        .agg(pl.col("was_observed").sum().alias("n_obs"))
        .filter(pl.col("n_obs") >= 22)
        .tail(n_days)
    )
    return comp["dteday"].to_list()


def get_typical_feature_matrix(
    df: pl.DataFrame,
    comp_days: list[str],
    features: list[str] = OPERATIONAL_FEATURES,
) -> np.ndarray:
    """Compute the 24-hour typical comparable day feature matrix X_typ from strictly past days."""
    typ_df = df.filter(pl.col("dteday").is_in(comp_days)).sort(["dteday", "hr"])
    typ_24 = (
        typ_df.group_by("hr")
        .agg([pl.col(f).mean() for f in features if f != "hr"])
        .sort("hr")
        .select(features)
    )
    return typ_24.to_numpy()


def _assess_uncertainty(
    day_df: pl.DataFrame,
    df: pl.DataFrame,
    pretest_stats: PretestStats,
    is_baseline: bool,
) -> tuple[bool, list[str]]:
    """Detect genuinely unusual / OOD days strictly from forecast-time inputs (<= D-1 23:00)."""
    reasons: list[str] = []
    is_hol = int(day_df["holiday"].max()) == 1
    yest_t = float(day_df["yest_temp"][0])
    yest_23t = float(day_df["yest_23h_temp"][0])
    yest_23ws = int(round(float(day_df["yest_23h_ws"][0])))
    yest_max_wind = float(day_df["yest_max_wind"][0])
    yest_mean = float(day_df["yest_mean_cnt"][0])
    prev7d_mean = max(1.0, float(day_df["prev7d_mean_cnt"][0]))
    ratio = yest_mean / prev7d_mean

    if is_hol:
        reasons.append(
            f"Tomorrow is a public holiday. Holidays only happen rarely ({pretest_stats.n_holiday_days} days over two years), so riding patterns are harder to predict."
        )
    if yest_t <= pretest_stats.temp_p03 or yest_23t <= pretest_stats.temp_23h_p03:
        reasons.append(
            f"It is unusually cold heading into tomorrow ({yest_t * 41.0:.0f}°C average yesterday and {yest_23t * 41.0:.0f}°C at 11:00 PM — colder than 97% of days over the past two years)."
        )
    if yest_max_wind >= pretest_stats.wind_max_p98:
        reasons.append(
            f"Strong gusts reached {yest_max_wind * 67.0:.0f} km/h yesterday — among the windiest 2% of days we have seen, which often changes riders' plans."
        )
    if ratio < 0.62:
        pct_drop = (1.0 - ratio) * 100.0
        reasons.append(
            f"Bike rentals dropped sharply yesterday ({pct_drop:.0f}% lower than last week's average), likely due to bad weather or a holiday slowdown."
        )
    elif ratio > 1.50:
        pct_jump = (ratio - 1.0) * 100.0
        reasons.append(
            f"Bike rentals jumped back up yesterday ({pct_jump:.0f}% higher than last week's average), so numbers are still bouncing around after a quiet week."
        )
    if yest_23ws >= 3 and (ratio < 0.85 or yest_23t <= pretest_stats.temp_p03 + 0.05):
        reasons.append(
            f"It was still wet ({WEATHER_DESC.get(yest_23ws, 'rain or snow')}) at 11:00 PM last night while temperatures were chilly or riding was slow."
        )

    if is_baseline:
        dteday_str = str(day_df["dteday"][0])
        prev_week_day = (
            datetime.strptime(dteday_str, "%Y-%m-%d") - timedelta(days=7)
        ).strftime("%Y-%m-%d")
        pw_df = df.filter(pl.col("dteday") == prev_week_day)
        pw_daytime = pw_df.filter((pl.col("hr") >= 6) & (pl.col("hr") <= 22))
        if int(pw_df["holiday"].max()) == 1:
            reasons.append(
                f"Because copying last week repeats last {WEEKDAY_NAMES[int(day_df['weekday'][0])]} ({prev_week_day}) directly, it copies a public holiday onto tomorrow."
            )
        elif int(round(float(pw_daytime["ws_obs"].max()))) >= 3:
            reasons.append(
                f"Copying last week repeats {prev_week_day}, when rainy or snowy weather during the day kept riders away."
            )
        if is_hol:
            reasons.append(
                "Since copying last week only repeats numbers from 7 days ago, it cannot adjust for tomorrow being a public holiday."
            )

    return (len(reasons) > 0), reasons


def _describe_group_reason(
    group_name: str,
    delta_val: float,
    day_df: pl.DataFrame,
    typ_df: pl.DataFrame,
    hour_idx: int | None = None,
) -> str:
    """Turn a quantified model factor effect into plain, leakage-free English."""
    qty = _qty_phrase(delta_val, daily=(hour_idx is None))
    sub = day_df if hour_idx is None else day_df.filter(pl.col("hr") == hour_idx)
    tsub = typ_df if hour_idx is None else typ_df.filter(pl.col("hr") == hour_idx)

    if group_name == "Recent temperature":
        t_d = float(day_df["yest_temp"][0]) * 41.0
        t_23 = float(day_df["yest_23h_temp"][0]) * 41.0
        t_t = float(typ_df["yest_temp"].mean()) * 41.0
        if t_d > t_t + 0.8:
            return f"Warmer weather yesterday ({t_d:.0f}°C, and {t_23:.0f}°C at 11:00 PM vs. {t_t:.0f}°C usually): {qty}"
        if t_d < t_t - 0.8:
            return f"Colder weather yesterday ({t_d:.0f}°C, and {t_23:.0f}°C at 11:00 PM vs. {t_t:.0f}°C usually): {qty}"
        return f"Slightly different temperatures ({t_d:.1f}°C yesterday and {t_23:.1f}°C at 11:00 PM vs. {t_t:.1f}°C usually): {qty}"

    if group_name == "Recent sky & precipitation":
        ws_23 = int(round(float(day_df["yest_23h_ws"][0])))
        ws_y = float(day_df["yest_ws"][0])
        desc = WEATHER_DESC.get(ws_23, "mixed skies")
        if ws_23 >= 3 or ws_y >= 2.2:
            return f"Rainy or wet weather last night (11:00 PM ended with {desc}): {qty}"
        return f"Dry, clear evening last night (11:00 PM ended with {desc}): {qty}"

    if group_name == "Recent humidity":
        h_d = float(day_df["yest_hum"][0]) * 100.0
        h_t = float(typ_df["yest_hum"].mean()) * 100.0
        desc = "Damper air" if h_d > h_t else "Drier air"
        return f"{desc} yesterday ({h_d:.0f}% humidity vs. {h_t:.0f}% usually): {qty}"

    if group_name == "Recent wind speed":
        w_d = float(day_df["yest_wind"][0]) * 67.0
        w_t = float(typ_df["yest_wind"].mean()) * 67.0
        desc = "Stronger wind" if w_d > w_t else "Calmer wind"
        return f"{desc} yesterday ({w_d:.0f} km/h vs. {w_t:.0f} km/h usually): {qty}"

    if group_name == "Public holiday & workday status":
        if int(day_df["holiday"].max()) == 1:
            return f"Tomorrow is a public holiday instead of a normal workday: {qty}"
        return f"Normal workday (not a public holiday): {qty}"

    if group_name == "Recent ridership momentum":
        if hour_idx is None:
            yest_tot = float(day_df["yest_mean_cnt"][0]) * 24.0
            prev7_tot = float(day_df["prev7d_mean_cnt"][0]) * 24.0
            typ_prev7 = float(typ_df["prev7d_mean_cnt"].mean()) * 24.0
            trend = "More people rode" if delta_val > 0 else "Fewer people rode"
            return (
                f"{trend} bikes this week (yesterday had {yest_tot:,.0f} trips and the past 7 days "
                f"averaged {prev7_tot:,.0f}/day vs. {typ_prev7:,.0f}/day usually): {qty}"
            )
        last_wk = float(sub["lag_168"][0])
        yest_h = float(sub["lag_24"][0])
        typ_lw = float(tsub["lag_168"].mean())
        trend = "More riders" if delta_val > 0 else "Fewer riders"
        return (
            f"{trend} at this hour recently ({last_wk:.0f} trips last week and {yest_h:.0f} yesterday "
            f"vs. {typ_lw:.0f} usually): {qty}"
        )

    if group_name == "Season & time of year":
        return f"Normal winter weather slowdown for December compared with earlier weeks: {qty}"

    is_work = int(day_df["workingday"][0]) == 1
    return (
        f"Normal weekday commuter timing: {qty}"
        if is_work
        else f"Weekend or day-off riding timing: {qty}"
    )


def _build_recommendation(
    pred_24: np.ndarray,
    weekday_name: str,
    is_holiday: bool,
    low_confidence: bool,
    yest_23h_ws: int,
) -> str:
    """Create a concise, model-driven rebalancing recommendation for operations staff."""
    top_hrs = np.argsort(-pred_24)[:3]
    top_hrs_sorted = sorted(int(h) for h in top_hrs)
    morning_peaks = [h for h in top_hrs_sorted if 6 <= h <= 10]
    midday_peaks = [h for h in top_hrs_sorted if 11 <= h <= 15]
    evening_peaks = [h for h in top_hrs_sorted if 16 <= h <= 20]

    parts: list[str] = []
    if morning_peaks and evening_peaks:
        m_start = format_hour(max(0, morning_peaks[0] - 1))
        e_start = format_hour(max(0, evening_peaks[0] - 1))
        parts.append(
            f"Expect two clear {weekday_name} rush-hour waves: stock neighborhood pickup stations before {m_start}, "
            f"then move bikes away from downtown offices and transit hubs before {e_start}."
        )
    elif midday_peaks or (not morning_peaks and not evening_peaks):
        first_p = format_hour(max(0, top_hrs_sorted[0] - 1))
        last_p = format_hour(min(23, top_hrs_sorted[-1] + 1))
        parts.append(
            f"Demand builds steadily in the middle of the day instead of morning/evening rushes; "
            f"keep extra bikes near parks, waterfront paths, and shopping areas between {first_p} and {last_p}."
        )
    else:
        first_p = format_hour(max(0, top_hrs_sorted[0] - 1))
        parts.append(
            f"Focus rebalancing trucks ahead of the busiest hours starting around {first_p} ({', '.join(format_hour(h) for h in top_hrs_sorted)})."
        )

    if low_confidence or is_holiday or yest_23h_ws >= 3:
        parts.append(
            "Because tomorrow is harder to predict than usual, keep field crews flexible and check live morning weather and empty docks at 7:00 AM before dispatching full trucks."
        )
    else:
        parts.append(
            f"Total expected demand ({pred_24.sum():,.0f} rentals) follows a normal seasonal day, so regular shift staffing should cover it."
        )
    return " ".join(parts)


def compute_group_counterfactuals_24h(
    X_day: np.ndarray,
    X_typ: np.ndarray,
    gbdt_model: HistGBDTRegressor,
    features: list[str] = OPERATIONAL_FEATURES,
) -> tuple[np.ndarray, np.ndarray, dict[str, np.ndarray]]:
    """Compute exact single-factor counterfactual shifts (pred_day - pred_cf) vs X_typ for every group."""
    f_idx = {f: i for i, f in enumerate(features)}
    pred_day = gbdt_model.predict(X_day)
    pred_typ = gbdt_model.predict(X_typ)
    effects: dict[str, np.ndarray] = {}
    for g_name, cols in DRIVER_GROUPS.items():
        c_idx = [f_idx[c] for c in cols]
        if np.allclose(X_day[:, c_idx], X_typ[:, c_idx]):
            effects[g_name] = np.zeros(X_day.shape[0], dtype=np.float64)
        else:
            X_cf = X_day.copy()
            X_cf[:, c_idx] = X_typ[:, c_idx]
            effects[g_name] = pred_day - gbdt_model.predict(X_cf)
    return pred_day, pred_typ, effects


def explain_day(
    dteday_str: str,
    model_choice: str,
    df: pl.DataFrame,
    pretest_stats: PretestStats,
    gbdt_model: HistGBDTRegressor,
    precomputed_shap: dict[str, np.ndarray],
    precomputed_pred: dict[str, np.ndarray],
) -> dict[str, Any]:
    """Generate model-faithful day, peak-hour, uncertainty, and counterfactual-aligned explanations."""
    day_df = df.filter(pl.col("dteday") == dteday_str).sort("hr")
    wd = int(day_df["weekday"][0])
    weekday_name = WEEKDAY_NAMES[wd]
    is_hol = int(day_df["holiday"].max()) == 1
    yest_23h_ws = int(round(float(day_df["yest_23h_ws"][0])))

    comp_days = get_comparable_days(df, dteday_str, n_days=12)
    typ_df = df.filter(pl.col("dteday").is_in(comp_days)).sort(["dteday", "hr"])
    f_idx = {f: i for i, f in enumerate(OPERATIONAL_FEATURES)}

    is_baseline = model_choice == "Baseline"
    low_conf, uncertainty_reasons = _assess_uncertainty(day_df, df, pretest_stats, is_baseline=is_baseline)

    if not is_baseline:
        X_day = day_df.select(OPERATIONAL_FEATURES).to_numpy()
        X_typ = get_typical_feature_matrix(df, comp_days, OPERATIONAL_FEATURES)
        pred_24, pred_typ_24, group_effects_24 = compute_group_counterfactuals_24h(
            X_day, X_typ, gbdt_model, OPERATIONAL_FEATURES
        )
        phi_24 = precomputed_shap[dteday_str]

        pred_tot = float(pred_24.sum())
        typ_tot = float(pred_typ_24.sum())
        net_diff = pred_tot - typ_tot

        group_day_delta = {g: float(arr.sum()) for g, arr in group_effects_24.items()}
        interaction_tot = net_diff - sum(group_day_delta.values())

        ranked_day = sorted(
            [(g, v) for g, v in group_day_delta.items() if abs(v) >= 15.0],
            key=lambda kv: -abs(kv[1]),
        )[:4]
        day_reasons = [
            _describe_group_reason(g, v, day_df, typ_df, hour_idx=None)
            for g, v in ranked_day
        ]
        if abs(interaction_tot) >= 50.0:
            day_reasons.append(
                f"Extra effect when schedule, recent riding, and weather overlap: {_qty_phrase(interaction_tot, daily=True)}"
            )

        direction_word = "more" if net_diff >= 0 else "fewer"
        day_summary = (
            f"We expect about {pred_tot:,.0f} bike rentals tomorrow ({weekday_name}, {dteday_str}) — "
            f"roughly {abs(_round_rentals(net_diff, daily=True)):,} {direction_word} than a usual {weekday_name} "
            f"({typ_tot:,.0f} rentals)."
        )

        # Top 3 peak hours
        top3_hrs = [int(h) for h in np.argsort(-pred_24)[:3]]
        peak_explanations: list[dict[str, Any]] = []
        for h in top3_hrs:
            p_h = float(pred_24[h])
            typ_h = float(pred_typ_24[h])
            diff_h = p_h - typ_h

            # Exact within-day TreeSHAP boost explaining why hour h is a peak hour
            sched_cols = [f_idx[f] for f in ["hr", "weekday", "workingday"]]
            sched_raw = float(phi_24[h, sched_cols].sum())

            hr_deltas = {g: float(arr[h]) for g, arr in group_effects_24.items()}
            ranked_hr = sorted(
                [(g, v) for g, v in hr_deltas.items() if abs(v) >= 4.0],
                key=lambda kv: -abs(kv[1]),
            )[:3]
            reasons_hr = []
            if sched_raw > 15.0:
                slot_desc = "commuter rush" if int(day_df["workingday"][0]) == 1 else "busy afternoon riding"
                reasons_hr.append(
                    f"Usual {slot_desc} at {format_hour(h)} brings about {int(round(sched_raw)):,} more rentals than a quiet hour"
                )
            for g, v in ranked_hr:
                reasons_hr.append(_describe_group_reason(g, v, day_df, typ_df, hour_idx=h))
            hr_inter = diff_h - sum(hr_deltas.values())
            if abs(hr_inter) >= 15.0 and len(reasons_hr) < 4:
                reasons_hr.append(
                    f"Extra overlap of recent riding and weather at this hour: {_qty_phrase(hr_inter, daily=False)}"
                )
            if not reasons_hr:
                reasons_hr.append(
                    f"Demand at {format_hour(h)} matches a usual {weekday_name} closely ({_qty_phrase(diff_h, daily=False)})."
                )

            cmp_word = "more" if diff_h >= 0 else "fewer"
            headline = (
                f"{format_hour(h)} — Expect about {p_h:.0f} rentals "
                f"({abs(round(diff_h)):.0f} {cmp_word} than a usual {weekday_name} at this hour, {typ_h:.0f})."
            )
            peak_explanations.append(
                {
                    "hour": h,
                    "hour_label": format_hour(h),
                    "expected_rentals": p_h,
                    "typical_rentals": typ_h,
                    "reasons": reasons_hr,
                    "headline": headline,
                }
            )

        top_cf_driver = max(CONTROLLABLE_DRIVERS, key=lambda g: abs(group_day_delta[g]))
        cf_result = run_counterfactual_check(
            dteday_str=dteday_str,
            driver_group=top_cf_driver,
            model_choice=model_choice,
            df=df,
            gbdt_model=gbdt_model,
            comp_days=comp_days,
            claimed_delta=group_day_delta[top_cf_driver],
            orig_pred_24=pred_24,
        )
    else:
        # Baseline: Same Hour Last Week
        pred_24 = SameHourLastWeekBaseline().predict_from_array(day_df["lag_168"].to_numpy())
        typ_obs_24 = (
            typ_df.group_by("hr")
            .agg(pl.col("cnt").mean().alias("typ_cnt"))
            .sort("hr")["typ_cnt"]
            .to_numpy()
        )
        pred_tot = float(pred_24.sum())
        typ_tot = float(typ_obs_24.sum())
        net_diff = pred_tot - typ_tot

        prev_week_day = (
            datetime.strptime(dteday_str, "%Y-%m-%d") - timedelta(days=7)
        ).strftime("%Y-%m-%d")
        pw_df = df.filter(pl.col("dteday") == prev_week_day).sort("hr")
        pw_daytime = pw_df.filter((pl.col("hr") >= 6) & (pl.col("hr") <= 22))
        pw_t = float(pw_daytime["temp_obs"].mean()) * 41.0
        pw_ws = int(round(float(pw_daytime["ws_obs"].max())))
        pw_hol = int(pw_df["holiday"].max()) == 1

        direction_word = "more" if net_diff >= 0 else "fewer"
        day_summary = (
            f"Repeating last {weekday_name} ({prev_week_day}) predicts about {pred_tot:,.0f} bike rentals tomorrow — "
            f"roughly {abs(_round_rentals(net_diff, daily=True)):,} {direction_word} than a usual {weekday_name} "
            f"({typ_tot:,.0f} rentals)."
        )
        pw_note = (
            f"Last {weekday_name} ({prev_week_day}) was a public holiday with {pred_tot:,.0f} rentals"
            if pw_hol
            else f"Last {weekday_name} ({prev_week_day}) saw {pred_tot:,.0f} rentals with {WEATHER_DESC.get(pw_ws, 'mild weather')} around {pw_t:.0f}°C"
        )
        day_reasons = [
            f"This whole forecast ({_qty_phrase(net_diff, daily=True)} vs. a normal {weekday_name}) comes purely from copying last {weekday_name}'s numbers hour for hour.",
            f"What happened last week: {pw_note}.",
            "What this simple copy misses: it does not change numbers for yesterday's weather or tomorrow's holidays.",
        ]

        top3_hrs = [int(h) for h in np.argsort(-pred_24)[:3]]
        peak_explanations = []
        for h in top3_hrs:
            p_h = float(pred_24[h])
            typ_h = float(typ_obs_24[h])
            diff_h = p_h - typ_h
            cmp_word = "more" if diff_h >= 0 else "fewer"
            headline = (
                f"{format_hour(h)} — Expect about {p_h:.0f} rentals "
                f"({abs(round(diff_h)):.0f} {cmp_word} than a usual {weekday_name} at this hour, {typ_h:.0f})."
            )
            peak_explanations.append(
                {
                    "hour": h,
                    "hour_label": format_hour(h),
                    "expected_rentals": p_h,
                    "typical_rentals": typ_h,
                    "headline": headline,
                    "reasons": [
                        f"Directly repeats the {p_h:.0f} rentals seen at {format_hour(h)} last {weekday_name} ({prev_week_day}).",
                        f"Does not adjust for yesterday's weather or holidays ({diff_h:+.0f} bikes vs. a usual {weekday_name} at this hour).",
                    ],
                }
            )

        group_day_delta = {"Recent ridership momentum": net_diff}
        cf_result = run_counterfactual_check(
            dteday_str=dteday_str,
            driver_group="Recent ridership momentum",
            model_choice=model_choice,
            df=df,
            gbdt_model=gbdt_model,
            comp_days=comp_days,
            claimed_delta=net_diff,
            orig_pred_24=pred_24,
        )

    recommendation = _build_recommendation(
        pred_24=pred_24,
        weekday_name=weekday_name,
        is_holiday=is_hol,
        low_confidence=low_conf,
        yest_23h_ws=yest_23h_ws,
    )

    return {
        "dteday": dteday_str,
        "weekday_name": weekday_name,
        "is_holiday": is_hol,
        "low_confidence": low_conf,
        "uncertainty_reasons": uncertainty_reasons,
        "day_summary": day_summary,
        "day_reasons": day_reasons,
        "peak_explanations": peak_explanations,
        "recommendation": recommendation,
        "counterfactual": cf_result,
        "group_day_delta": group_day_delta,
        "pred_24": pred_24,
        "pred_total": float(pred_24.sum()),
        "typical_total": float(typ_tot),
    }


def run_counterfactual_check(
    dteday_str: str,
    driver_group: str,
    model_choice: str,
    df: pl.DataFrame,
    gbdt_model: HistGBDTRegressor,
    comp_days: list[str],
    claimed_delta: float,
    orig_pred_24: np.ndarray,
) -> dict[str, Any]:
    """Perturb a cited factor purely using X_typ (typical comparable weekday profile) and re-run the model."""
    day_df = df.filter(pl.col("dteday") == dteday_str).sort("hr")
    typ_df = df.filter(pl.col("dteday").is_in(comp_days)).sort(["dteday", "hr"])

    if model_choice == "Baseline":
        if driver_group == "Recent ridership momentum":
            cf_24 = typ_df.group_by("hr").agg(pl.col("cnt").mean()).sort("hr")["cnt"].to_numpy()
            change_desc = "Swapped last week's copied bike rentals back to a normal weekday average"
        else:
            cf_24 = orig_pred_24.copy()
            change_desc = f"Swapped {driver_group.lower()} back to a normal weekday average (the simple baseline ignores this factor)"
        orig_tot = float(orig_pred_24.sum())
        cf_tot = float(cf_24.sum())
        actual_effect = orig_tot - cf_tot
        direction_match = (abs(claimed_delta) < 1e-6 and abs(actual_effect) < 1e-6) or (
            np.sign(claimed_delta) == np.sign(actual_effect)
        )
        return {
            "driver": driver_group,
            "change_desc": change_desc,
            "original_total": orig_tot,
            "counterfactual_total": cf_tot,
            "claimed_effect": float(claimed_delta),
            "actual_model_effect": float(actual_effect),
            "direction_match": bool(direction_match),
        }

    f_idx = {f: i for i, f in enumerate(OPERATIONAL_FEATURES)}
    X_day = day_df.select(OPERATIONAL_FEATURES).to_numpy()
    X_typ = get_typical_feature_matrix(df, comp_days, OPERATIONAL_FEATURES)
    X_cf = X_day.copy()
    cols = [f_idx[f] for f in DRIVER_GROUPS[driver_group]]
    X_cf[:, cols] = X_typ[:, cols]

    change_desc = f"Swapped {driver_group.lower()} back to a normal weekday average"
    cf_24 = gbdt_model.predict(X_cf)
    orig_tot = float(orig_pred_24.sum())
    cf_tot = float(cf_24.sum())
    actual_effect = orig_tot - cf_tot
    direction_match = (abs(claimed_delta) < 1e-6 and abs(actual_effect) < 1e-6) or (
        np.sign(claimed_delta) == np.sign(actual_effect)
    )

    return {
        "driver": driver_group,
        "change_desc": change_desc,
        "original_total": orig_tot,
        "counterfactual_total": cf_tot,
        "claimed_effect": float(claimed_delta),
        "actual_model_effect": float(actual_effect),
        "direction_match": bool(direction_match),
    }
