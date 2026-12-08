# Bike-Share Demand Planner with Explainable Forecasts

An hourly bike-share demand forecasting and operations planning tool built on the UCI Bike Sharing Dataset (`hour.csv`, 2011–2012), featuring rolling 24-hour-ahead forecasts for the held-out 28-day test period (`2012-12-04` to `2012-12-31`), model comparison, zero-leakage past-only inputs, and counterfactual-verified plain-language explanations.

## Demo Video

- **Demo Video Link:** `[Add MP4 file path or unlisted Loom/YouTube link here]`

## Project Structure

- `app.py` — Streamlit planning web application (date picker, 24-hour predicted vs. actual chart, model selector, top 3 peak hours, error summary, plain-language explanation panel, live counterfactual check, operator recommendation, and model comparison/tuning view)
- `run_pipeline.py` — Runs pre-test rolling validation tuning, evaluates all 3 approaches on the 28-day held-out test set, runs the 3-regime weather comparison ablation, computes exact TreeSHAP and 168 counterfactual faithfulness checks, and writes `artifacts/model_bundle.pkl` and `artifacts/evaluation_summary.json`
- `src/data.py` — Dataset download/loading, continuous `17,544`-hour grid alignment, strictly origin-aligned `>= 24h` demand lags and `<= D-1 23:00` observed weather features, plus comparison-only synthetic forecast-scenario and oracle feature lists
- `src/models.py` — `SameHourLastWeekBaseline`, `SeasonalARModel` (daily-differenced `(1 - B^24)` CLS autoregressive model without MA terms), and `HistGBDTRegressor` with vectorized exact path-dependent TreeSHAP
- `src/explainer.py` — Plain-language day and peak-hour explanation generator, pre-test OOD uncertainty detector, operator recommendations, and exact `X_typ` counterfactual validator
- `tests/test_bikeshare_planner.py` — Automated test suite verifying data integrity, split separation, zero leakage, 28×24 rolling predictions, TreeSHAP exactness, 168/168 counterfactual consistency, model switching, uncertainty alerts, and Streamlit `AppTest`
- `explanation_writeup.md` — One-page technical write-up of the explanation method, limitations, and validation
- `PROJECT_AUDIT.md` — Requirement-by-requirement QA audit report
- `requirements.txt` — Open-source Python dependencies

## Setup & Run Instructions

### 1. Create and activate a virtual environment

On Windows (PowerShell):

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```



On macOS / Linux:

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

### 2. Run training, tuning, and 28-day rolling evaluation

*(Precomputed artifacts are already saved in `artifacts/`, or regenerate them from scratch on CPU in ~5.5 minutes; `run_pipeline.py` automatically downloads `data/hour.csv` from UCI if missing.)*

```bash
python run_pipeline.py
```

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

All forecasts for day $D$ are issued from `11:00 PM` on day $D-1$ using strictly non-leaky inputs:
- **Calendar schedule for day $D$:** hour of day, weekday, working-day flag, public holiday flag, month, season, and year.
- **Historical demand up to $D-1$ 11:00 PM:** `24h`, `48h`, `168h`, and `336h` lags, 4-week same-hour average, yesterday's mean rentals, and trailing 7-day average.
- **Past-only observed weather up to $D-1$ 11:00 PM:** yesterday's mean temperature, humidity, wind speed, sky condition, and 11:00 PM origin readings. No day-$D$ observed weather (`temp`, `atemp`, `hum`, `windspeed`, `weathersit`), `casual`, `registered`, or intra-day demand lags (`1h–23h`) are used by the deployed model.

## Summary of Held-Out 28-Day Test Results (`2012-12-04` to `2012-12-31`)

Evaluated over the `670` recorded hourly rows in `data/hour.csv` across the 28-day test period (all `28` days output `24` hourly predictions; `2` missing hourly records are filled with zero for chart continuity; these are not observed rental counts):

| Approach | Category | Test MAE | Test RMSE | CPU Run Time | Selected |
|---|---|---:|---:|---:|:---:|
| Same Hour Last Week | Simple Baseline | 62.88 | 110.18 | 0.002s | No |
| Seasonal AR: `(1-B^24) AR(1,2,24,168)` | Classical Time-Series (AR, no MA terms) | 50.54 | 76.98 | 0.020s | No |
| HistGBDT (Calendar + Lags + Past-Only Weather `<= D-1 23:00`) | Feature-Based | 47.87 | 77.43 | 16.81s | Yes |
