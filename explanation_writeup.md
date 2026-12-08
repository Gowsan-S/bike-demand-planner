# Explanation Method, Limitations, and Validation

## 1. Forecast-Time Legitimacy and Model Faithfulness

All operational forecasts for day $D$ are issued from a strict forecast origin at 11:00 PM on day $D-1$. Only three leakage-free categories of inputs are exposed to the deployed model and explanation engine: (1) tomorrow's deterministic calendar schedule (hour, weekday, working-day status, public holiday flag, month, season, and year), (2) observed hourly demand strictly up to 11:00 PM on $D-1$ (same-hour lags at 24h, 48h, 168h, and 336h, 4-week same-hour average, yesterday's mean, and 7-day rolling mean), and (3) **past-only observed weather up to 11:00 PM on $D-1$** (yesterday's mean temperature, humidity, wind speed, sky condition, and 11:00 PM origin readings). Target splits (`casual`, `registered`), intra-day demand lags (`1h–23h`), feels-like temperature (`atemp`), and all day-$D$ actual weather observations are excluded from the operational model; synthetic 6-hour forecast scenarios and oracle observed-weather runs are kept strictly as comparison benchmarks.

Explanations are computed dynamically from the active model selected in the app:

- **HistGBDT (Counterfactual-Aligned Comparable Attribution + TreeSHAP Peak Structure):** For any selected day $D$, we retrieve the trailing 12 complete non-holiday days of the same weekday strictly prior to $D$ and compute their average 24-hour feature profile $X_{\text{typ}}$. To guarantee that every cited factor's direction and magnitude exactly reflect how the trained `HistGBDT` model responds to changing that factor, each disjoint driver group $g$ (public holiday/workday status, recent ridership momentum, recent temperature, recent sky & precipitation, recent humidity, recent wind speed, day/hour timing, and season/time of year) is evaluated directly on the trained model:
  $$\Delta^{\text{CF}}_g(h) = \hat{y}(X_D)_h - \hat{y}\!\left(X_D[g \leftarrow X_{\text{typ}}]\right)_h.$$
  Day-level explanations sum $\Delta^{\text{CF}}_g(h)$ over $h=0\dots 23$ and explicitly report any non-linear cross-group interaction residual $\Delta_{\text{int}} = (\hat{Y}_D - \hat{Y}_{\text{typ}}) - \sum_g \Delta^{\text{CF}}_g$ when $|\Delta_{\text{int}}| \ge 50$ rentals so totals reconcile cleanly. For the top 3 peak hours, within-day commute/time-of-day prominence is quantified from exact path-dependent `tree_shap` ($\phi_{D, h^*, \text{schedule}}$), paired with the peak hour's comparable-day deltas $\Delta^{\text{CF}}_g(h^*)$. All internal feature names are translated into plain operator units (°C, % humidity, km/h wind, sky conditions, and bike counts).
- **Same Hour Last Week (Baseline):** When switched to the baseline, explanations truthfully attribute 100% of the forecast to repeating day $D-7$ hour-for-hour, summarize $D-7$'s observed weather and holiday context, and explicitly warn that tomorrow's holiday status and recent weather changes are ignored.

## 2. Honest Uncertainty on Unusual Days

Using thresholds calibrated strictly from pre-test history (`dteday < 2012-12-04`), the explainer flags lower reliability only under meaningful out-of-distribution or regime-shift signals: public holidays (19 training days), extreme cold in the bottom 3% ($\le 8.8^\circ\text{C}$), top 2% peak winds ($\ge 44\text{ km/h}$), sharp recent ridership shifts (yesterday $< 62\%$ or $> 150\%$ of the prior 7-day average), or precipitation active at 11:00 PM alongside cold or suppressed demand. Across the 28 test days, this flags 8 genuinely disrupted or extreme days (including Christmas Day, the post-Christmas slump, post-storm weekdays, and extreme cold/gale days) without false alarms on routine December workdays. Under the baseline, warnings also trigger whenever the copied day $D-7$ was itself a holiday or precipitation day.

## 3. Limitations

1. **No live meteorological forecast in past-only mode:** Operating with zero day-$D$ weather inputs eliminates all future weather leakage (`MAE = 47.87` vs. `62.88` baseline) but cannot foresee sudden next-day storms (such as `2012-12-09` or `2012-12-26`) until weather enters evening origin readings—hence why the synthetic forecast-scenario ablation (`MAE = 39.62`) is shown separately in the comparison view.
2. **Non-additive tree interactions:** Because `HistGBDT` models joint interactions across momentum, holiday schedule, and weather, single-factor counterfactual shifts do not sum linearly to the total gap on rare multi-shock days (requiring the explicit combined interaction note).
3. **Unflagged calendar anomalies:** Dates adjacent to major holidays (such as Christmas Eve `2012-12-24`, `holiday=0`) experience sharp behavioral drops not marked in the public holiday flag.

## 4. Validation of Explanations

1. **Exact TreeSHAP Additivity Check:** Across all 672 test-period hours, vectorized `tree_shap` achieved a maximum additivity residual of `1.82e-12` rentals relative to raw model outputs.
2. **Exhaustive Counterfactual Audit (All 28 Days × 6 Factors = 168 Cases):** Perturbing each controllable driver purely toward $X_{\text{typ}}$ and re-running `HistGBDT` achieved **168/168 (100.0%) directional agreement**, a maximum magnitude discrepancy of **`1.42e-12`** rentals, and Pearson correlation **`r = 1.0000`**. The same live check is exposed interactively in the web app for both `HistGBDT` and `Baseline`.
