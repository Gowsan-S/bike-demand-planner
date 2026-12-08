# Bike Demand Planner — Explainable Bike-Share Forecasting

An hourly bike-share demand forecasting, crew dispatch planning, and explainability dashboard built on the UCI Bike Sharing Dataset (`hour.csv`, `2011–2012`). It issues rolling 24-hour-ahead forecasts from `11:00 PM` the night before across the held-out 28-day test period (`2012-12-04` to `2012-12-31`), pairs predictions with plain-language comparable-day and TreeSHAP explanations verified via live counterfactual checks, and alerts operators to unusual low-confidence days using strictly non-leaky inputs.

## Demo Video

- **Demo Video Link:** `[https://youtu.be/fcpITWwIonI]`

## Web App Overview (4 Views)

Launch the Streamlit dashboard with `python -m streamlit run app.py` and use the sidebar controls to pick any date in `2012-12-04`–`2012-12-31` (default `2012-12-18`) and switch live between **`Smart Forecast`** (`HistGBDT`) and **`Simple Repeat (Same Hour Last Week)`**:

1. **Rolling Forecast**
   - KPI strip: **Bikes Needed Tomorrow**, **Forecast Total**, **Actually Rented**, **Avg. Miss / Hour (MAE)**, and **Big-Miss Score (RMSE)**
   - Interactive 24-hour predicted vs. actual Plotly chart highlighting **Peak #1–#3**
   - **Top 3 Busiest Hours** comparison table and a 2×2 **What Crews Should Do Tomorrow** operations grid (**When Riders Show Up**, **When to Move Bikes**, **Crew Size Needed**, **How Sure This Plan Is**)
   - Automatic warning banners on unusual or disruption days (e.g., public holidays, severe cold/wind, sharp ridership swings, or late-evening precipitation alongside cold/low demand)
2. **Explanation**
   - **Why Tomorrow Is Higher or Lower** summary comparing tomorrow against the trailing 12 comparable non-holiday weekdays
   - Horizontal factor chart (**What Pushed Tomorrow Up or Down**) + **Main Reasons** and **Extra Effect When Factors Overlap** panels
   - Expandable **Why the 3 Busiest Hours Stand Out** breakdown combining exact path-dependent TreeSHAP peak structure with counterfactual comparable-day deltas
   - Explicit **Forecast Is Less Reliable Today — Why** panel whenever uncertainty checks trigger
   - Interactive **Try Changing One Factor (What-If Check)** counterfactual verifier confirming in real time whether changing a cited factor moves the active model in the exact direction and magnitude explained (`VERIFIED`)
3. **Model Comparison**
   - Side-by-side 28-day accuracy (`MAE`, `RMSE`) and runtime charts/tables across `Same Hour Last Week`, `Seasonal AR`, and `Smart Forecast (HistGBDT)`
   - Rationale explaining why `HistGBDT` was selected (`47.87` avg. absolute error bikes/hr vs. `50.54` Seasonal AR and `62.88` baseline, `16.81s` 28-day runtime, and rich feature explanations)
   - Expandable **Settings We Tested Before Picking the Winner** pre-test validation table, **Proof We Never Peek at Tomorrow's Weather** 3-regime weather ablation chart & table, and **Rules on What Information Can Be Used at 11:00 PM**
4. **Safety & Accuracy Check**
   - Audit scorecard summarizing **168/168 (100%)** counterfactual directional checks, **28/28 days (672 hrs)** coverage, exact TreeSHAP additivity, and zero counterfactual gap
   - 28-day **Daily Forecast Error — Dec 4–31, 2012** bar chart distinguishing normal days from flagged less-certain days
   - **Trust & Fairness Checklist** (`10/10 Passed` automated test status) and expandable day-by-day December audit log

## Project Structure

- [app.py](app.py) — Streamlit application entry point, cached artifact/data loading, model selection routing, and top status header
- [src/ui.py](src/ui.py) — Enterprise light-theme CSS, sidebar navigation, 4 page renderers, and interactive Plotly charts
- [src/data.py](src/data.py) — UCI dataset auto-download/extraction (`ensure_dataset`), continuous `17,544`-hour grid alignment, strictly `<= D-1 23:00` feature engineering (`OPERATIONAL_FEATURES`), and isolated comparison-only weather feature sets (`FORECAST_SCENARIO_FEATURES`, `ORACLE_WEATHER_FEATURES`)
- [src/models.py](src/models.py) — `SameHourLastWeekBaseline`, `SeasonalARModel` (daily-differenced `(1 - B^24) AR(1,2,24,168)` via conditional least squares without MA terms), and custom NumPy `HistGBDTRegressor` with vectorized exact path-dependent TreeSHAP
- [src/explainer.py](src/explainer.py) — Comparable-day (`X_typ`) counterfactual attribution, peak-hour TreeSHAP reasoning, pre-test OOD uncertainty detection (`compute_pretest_stats`, `_assess_uncertainty`), operator recommendations, and live counterfactual checks (`run_counterfactual_check`)
- [run_pipeline.py](run_pipeline.py) — Runs pre-test rolling validation (`VAL_FOLDS`: `2012-10-09`–`2012-12-03`), evaluates all 3 models on `2012-12-04`–`2012-12-31`, runs the 3-regime weather ablation and `168` counterfactual checks, and writes `artifacts/model_bundle.pkl` and `artifacts/evaluation_summary.json`
- [tests/test_bikeshare_planner.py](tests/test_bikeshare_planner.py) — Automated 10-test suite (`test_01`–`test_10`) verifying data integrity, split separation, zero future leakage, `28 × 24` rolling predictions, plain-language & TreeSHAP additivity, `168/168` counterfactuals, model switching, uncertainty warnings, metric reproducibility, and multi-page Streamlit `AppTest` checks
- [.streamlit/config.toml](.streamlit/config.toml) — Light-mode Streamlit theme configuration
- [artifacts/](artifacts/) — Precomputed `model_bundle.pkl` and `evaluation_summary.json`
- [explanation_writeup.md](explanation_writeup.md) — One-page technical write-up covering forecast-time legitimacy, explanation method, limitations, and validation
- [requirements.txt](requirements.txt) — Open-source Python dependencies (`numpy`, `polars`, `matplotlib`, `plotly`, `streamlit`, `requests`)

## Setup & Run Instructions

### 1. Create and activate a virtual environment

On Windows (PowerShell):

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

*(If PowerShell script execution is restricted, run `Set-ExecutionPolicy -Scope Process Bypass` first or invoke `.\.venv\Scripts\python.exe` directly.)*

On macOS / Linux:

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

### 2. Run training, tuning, and 28-day rolling evaluation *(optional — precomputed artifacts included)*

Precomputed artifacts are already saved in `artifacts/`. To regenerate them from scratch on CPU (~`5.5` minutes; `326.03s` recorded in `evaluation_summary.json`), run:

```bash
python run_pipeline.py
```

*(Automatically downloads and extracts `data/hour.csv` from UCI if missing.)*

### 3. Run the automated test suite

```bash
python -m unittest discover -s tests -v
```

### 4. Launch the Streamlit web app

```bash
python -m streamlit run app.py
```

Then open the local URL printed by Streamlit (typically `http://localhost:8501`).

## Forecast-Time Inputs & Leakage Policy

All operational forecasts for day $D$ are issued from a strict origin at `11:00 PM` on day $D-1$ using only leakage-free inputs (`OPERATIONAL_FEATURES`, 20 features):
- **Calendar schedule for day $D$:** hour (`hr`), `weekday`, `workingday`, `holiday`, month (`mnth`), `season`, and year (`yr`).
- **Historical demand up to $D-1$ `11:00 PM`:** exact lags `lag_24`, `lag_48`, `lag_168`, `lag_336`, 4-week same-hour average (`same_hr_4wk_mean`), yesterday's mean (`yest_mean_cnt`), and prior 7-day average (`prev7d_mean_cnt`).
- **Past-only observed weather up to $D-1$ `11:00 PM`:** yesterday's mean temperature (`yest_temp`), humidity (`yest_hum`), wind speed (`yest_wind`), sky condition (`yest_ws`), plus `11:00 PM` origin temperature and sky condition (`yest_23h_temp`, `yest_23h_ws`).

Target splits (`casual`, `registered`), intra-day demand lags (`1h–23h`), feels-like temperature (`atemp`), and all day-$D$ actual weather observations (`temp_obs`, `hum_obs`, `wind_obs`, `ws_obs`) and `*_fcst` proxies are excluded from the deployed model and UI explanations.

## Summary of Held-Out 28-Day Test Results (`2012-12-04` to `2012-12-31`)

Evaluated over the `670` recorded hourly rows in `data/hour.csv` across the 28-day held-out test period (all `28` test days produce `24` hourly forecasts; the `2` unrecorded hours are filled with `0` only for 24-hour chart continuity and excluded from error metrics):

| Approach | Category | Test MAE | Test RMSE | CPU Run Time | Selected |
|---|---|---:|---:|---:|:---:|
| Same Hour Last Week | Simple Baseline | 62.88 | 110.18 | 0.002s | No |
| Seasonal AR: `(1-B^24) AR(1,2,24,168)` | Classical Time-Series (AR, no MA terms) | 50.54 | 76.98 | 0.020s | No |
| HistGBDT (`Calendar + Lags + Past-Only Weather <= D-1 23:00`) | Feature-Based Gradient Boosting | 47.87 | 77.43 | 16.81s | Yes |

### Weather Information Ablation (`HistGBDT`)

| Weather Regime | Usage | Val MAE (`Oct–Dec 3`) | Test MAE (`Dec 4–31`) | Test RMSE |
|---|---|---:|---:|---:|
| Strict past-only weather (`<= D-1 23:00` observed) | **Deployed in App** | 50.86 | 47.87 | 77.43 |
| Simulated 6h-block forecast scenario (synthetic proxy) | Comparison Only | 44.58 | 39.62 | 63.34 |
| Oracle actual hourly weather (day-$D$ actuals) | Comparison Only (Never Deployed) | 41.56 | 35.71 | 56.34 |

### Pre-Test Tuning & Explainability Validation Highlights

- **Pre-Test Tuning (`VAL_FOLDS`):** Evaluated 4 tuning dimensions strictly before `2012-12-04` — training window (`180d`: `55.19` vs. `365d`: `50.54` vs. all `~22 mo`: `50.86` MAE / lower `82.34` RMSE), extended lag history (`54.77` basic -> `50.86` extended MAE), `HistGBDT` complexity (`depth=4, 200 trees`: `52.98` MAE / `12.72s`; balanced `depth=6, 250 trees`: `50.86` MAE / `35.88s`; `depth=8, 300 trees`: `50.01` MAE / `65.48s`), and `Seasonal AR` lag spec/window (`28d AR(1,2,24)`: `81.12` -> `84d AR(1,2,24,168)`: `78.21` MAE).
- **Exact TreeSHAP & Counterfactual Audit:** Across all `672` test hours, vectorized `tree_shap` achieves a max additivity residual of `1.82e-12` rentals. Perturbing each of the `6` controllable driver groups toward $X_{\text{typ}}$ across all `28` test days (`168` cases) achieves **168/168 (100.0%) directional agreement**, max magnitude discrepancy of `1.42e-12` rentals, and Pearson `r = 1.0000`.
- **OOD Uncertainty Coverage:** Pre-test quantile and disruption rules flag `8/28` December days (holidays, extreme cold/wind, sharp ridership swings, or `11:00 PM` precipitation alongside cold/low demand) without false alarms on routine workdays.
