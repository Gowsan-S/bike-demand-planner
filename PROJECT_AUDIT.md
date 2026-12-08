# Project Audit Report: Bike-Share Demand Planner with Explainable Forecasts

**Audit Scope:** Post-fix verification against [problemstatement.md](file:///d:/bikeshare/problemstatement.md) and Sections A–E + Testing criteria.  
**Audit Method:** Full inspection of source code and generated artifacts, execution of `run_pipeline.py` (`326.03s` CPU), execution of the 9-test in-repo automated suite (`python -m unittest discover -s tests -v`), Streamlit `AppTest`, and live HTTP `python -m streamlit run app.py` server check (`HTTP 200`).

---

## Summary Scorecard

| Area | Total Items | PASS | PARTIAL | FAIL | NOT VERIFIED |
|---|---:|---:|---:|---:|---:|
| A. Model Comparison | 6 | 6 | 0 | 0 | 0 |
| B. Data Leakage | 6 | 6 | 0 | 0 | 0 |
| C. Explainability | 9 | 9 | 0 | 0 | 0 |
| D. Streamlit App | 8 | 8 | 0 | 0 | 0 |
| E. Submission | 5 | 2 | 1 | 2 | 0 |
| **Checklist Total (A–E)** | **34** | **31** | **1** | **2** | **0** |
| Automated In-Repo Test Suite | 1 | 1 | 0 | 0 | 0 |
| **Combined Total (A–E + Tests)** | **35** | **32** | **1** | **2** | **0** |

---

## A. Model Comparison

### A1. Simple same-hour-last-week baseline
- **Status:** `PASS`
- **1. Evidence:** `src/models.py` (`SameHourLastWeekBaseline`, lines 10–16); `run_pipeline.py` (lines 222–230); `tests/test_bikeshare_planner.py` (`test_04`, `test_09`).
- **2. What you tested:** Executed `run_pipeline.py` and `test_09_pipeline_reproducibility_and_app` on the 670 observed test hours (`2012-12-04` to `2012-12-31`).
- **3. Actual result:** MAE = `62.88` (`62.8761`), RMSE = `110.18` (`110.1835`), CPU runtime = `0.002s`. Reproduced cleanly in `unittest`.
- **4. What needs fixing:** Nothing.

### A2. Feature-based ML model
- **Status:** `PASS`
- **1. Evidence:** `src/models.py` (`HistGBDTRegressor`, lines 62–305); `src/data.py` (`OPERATIONAL_FEATURES`, lines 38–59); `run_pipeline.py` (`evaluate_gbdt_test`, lines 98–126, 252).
- **2. What you tested:** Executed `run_pipeline.py` and `test_09_pipeline_reproducibility_and_app` using strictly leakage-free `OPERATIONAL_FEATURES` (`<= D-1 23:00` weather + `>= 24h` lags + calendar).
- **3. Actual result:** MAE = `47.87` (`47.8739`), RMSE = `77.43` (`77.4326`), CPU runtime = `16.805s` (`-23.9%` MAE vs. baseline). Hardcoded `"~15s"` note removed and replaced with dynamic `gbdt_dt`.
- **4. What needs fixing:** Nothing.

### A3. Classical or pretrained time-series model
- **Status:** `PASS`
- **1. Evidence:** `src/models.py` (`SeasonalARModel`, lines 19–59); `run_pipeline.py` (lines 232–249, 261–268); `app.py` (Tab 2); `README.md`.
- **2. What you tested:** Inspected class name, docstrings, UI labels, and executed `run_pipeline.py` + `test_04_all_28_rolling_forecast_days`.
- **3. Actual result:** Accurately renamed and documented everywhere as `SeasonalARModel` (`Seasonal AR: (1-B^24) AR(1,2,24,168)`, explicitly stating no MA terms). MAE = `50.54` (`50.5428`), RMSE = `76.98` (`76.9760`), CPU runtime = `0.020s`.
- **4. What needs fixing:** Nothing.

### A4. MAE and RMSE comparison
- **Status:** `PASS`
- **1. Evidence:** `src/data.py` (`compute_metrics`, lines 302–309); `run_pipeline.py` (lines 255–281, 355); `app.py` (lines 318–331); `artifacts/evaluation_summary.json`.
- **2. What you tested:** Verified `artifacts/evaluation_summary.json` metrics and `app.py` Tab 2 rendering (`test_09`).
- **3. Actual result:** All 3 models' MAE/RMSE render cleanly and `evaluation_rows_note` + Tab 2 + `README.md` explicitly note evaluation on the `670` recorded hours in `data/hour.csv` (`28` rolling days; `2` unrecorded zero-trip night hours shown as `0` in 24h charts).
- **4. What needs fixing:** Nothing.

### A5. Runtime comparison
- **Status:** `PASS`
- **1. Evidence:** `run_pipeline.py` (lines 222–280); `app.py` (lines 322–329); `artifacts/evaluation_summary.json`.
- **2. What you tested:** Ran `run_pipeline.py` on CPU and verified logged runtimes.
- **3. Actual result:** Baseline `0.002s`, Seasonal AR `0.020s`, HistGBDT `16.805s`; stale `"~15s"` string fixed to dynamically match `gbdt_dt` (`16.81s`). Total pipeline runtime `326.03s` (`5m28s`, `< 10 min`).
- **4. What needs fixing:** Nothing.

### A6. At least 3 tuning settings and their results
- **Status:** `PASS`
- **1. Evidence:** `run_pipeline.py` (`evaluate_gbdt_cv`, `evaluate_sar_cv`, lines 32–95, 134–206); `app.py` (lines 339–351); `artifacts/evaluation_summary.json`.
- **2. What you tested:** Re-ran all 4 tuning settings on `VAL_FOLDS` (`2012-10-09..2012-12-03`) inside `run_pipeline.py`.
- **3. Actual result:** Training Window (`180d` MAE `55.19` -> `all ~22 mo` `50.86`), Lag Features (`basic` `54.77` -> `extended` `50.86`), Model Depth & Trees (`depth=4, 200` MAE `52.98` in `12.7s`, `depth=6, 250` MAE `50.86` in `35.9s`, `depth=8, 300` MAE `50.01` in `65.5s`), and Seasonal AR Spec & History (`28d` MAE `81.12` -> `AR(1,2,24,168), 84d` MAE `78.21`), plus explicit speed/simplicity justification in Tab 2.
- **4. What needs fixing:** Nothing.

---

## B. Data Leakage

### B1. Last 28 days are exclusively held out
- **Status:** `PASS`
- **1. Evidence:** `src/data.py` (`TEST_START_DATE = "2012-12-04"`); `tests/test_bikeshare_planner.py` (`test_02_train_test_separation`).
- **2. What you tested:** Ran `test_02` verifying test dates (`2012-12-04`..`2012-12-31`, 28 days) and pre-test filters (`dteday < TEST_START_DATE`).
- **3. Actual result:** `ok`.
- **4. What needs fixing:** Nothing.

### B2. Rolling 24-hour-ahead forecasts for every test day
- **Status:** `PASS`
- **1. Evidence:** `run_pipeline.py` (lines 116–124, 239–247); `tests/test_bikeshare_planner.py` (`test_04_all_28_rolling_forecast_days`).
- **2. What you tested:** Ran `test_04` verifying `24` predictions (`hr` `0..23`) for each of the `28` test days across all 3 models.
- **3. Actual result:** `ok` (`28/28` days × `24` predictions, `0` NaNs, all `>= 0`).
- **4. What needs fixing:** Nothing.

### B3. No future rental values used in features
- **Status:** `PASS`
- **1. Evidence:** `src/data.py` (`OPERATIONAL_FEATURES`, lines 211–299); `tests/test_bikeshare_planner.py` (`test_03_no_forecast_leakage`).
- **2. What you tested:** Ran `test_03` checking forbidden target columns and exact shift alignments (`lag_24`, `lag_168`).
- **3. Actual result:** `ok`.
- **4. What needs fixing:** Nothing.

### B4. No future actual weather used as a prediction input
- **Status:** `PASS`
- **1. Evidence:** `src/data.py` (`OPERATIONAL_FEATURES`, `FORECAST_SCENARIO_FEATURES`, `ORACLE_WEATHER_FEATURES`, lines 38–103); `run_pipeline.py` (`weather_ablation`, lines 283–305); `tests/test_bikeshare_planner.py` (`test_03_no_forecast_leakage`).
- **2. What you tested:** Ran `test_03` confirming `OPERATIONAL_FEATURES` excludes all day-D observed weather (`temp_obs`, `hum_obs`, `wind_obs`, `ws_obs`, `atemp`) and all `*_fcst` columns, and verifying `yest_temp[D] == mean(temp_obs[D-1])`. Checked `weather_ablation` in `evaluation_summary.json`.
- **3. Actual result:** Deployed model uses strictly `<= D-1 23:00` observed weather (`Test MAE 47.87`), while synthetic 6h forecast scenario (`Test MAE 39.62`) and leaky oracle actual weather (`Test MAE 35.71`) are isolated strictly in Tab 2 comparison.
- **4. What needs fixing:** Nothing.

### B5. No test data used during model tuning
- **Status:** `PASS`
- **1. Evidence:** `src/data.py` (`VAL_FOLDS`, lines 18–21); `tests/test_bikeshare_planner.py` (`test_02`).
- **2. What you tested:** Ran `test_02` verifying `VAL_FOLDS` (`2012-10-09..2012-12-03`) strictly precedes `TEST_START_DATE`.
- **3. Actual result:** `ok`.
- **4. What needs fixing:** Nothing.

### B6. Explain exactly which features are available at forecast time
- **Status:** `PASS`
- **1. Evidence:** `app.py` (caption lines 133–135; Tab 2 lines 353–369); `README.md` (lines 67–72); `explanation_writeup.md` (Section 1).
- **2. What you tested:** Inspected `app.py`, `README.md`, and `explanation_writeup.md` and ran `AppTest` in `test_09`.
- **3. Actual result:** All documentation and UI views clearly state exact `11:00 PM` forecast-origin inputs and excluded future columns.
- **4. What needs fixing:** Nothing.

---

## C. Explainability

### C1. Day-level natural-language explanation
- **Status:** `PASS`
- **1. Evidence:** `src/explainer.py` (`explain_day`, lines 376–401, 476–494); `tests/test_bikeshare_planner.py` (`test_05`).
- **2. What you tested:** Ran `test_05` across all `28` test days × `2` models.
- **3. Actual result:** `ok` (non-empty plain-language day summaries and quantified reasons, with joint tree interaction line when `|interaction| >= 50`).
- **4. What needs fixing:** Nothing.

### C2. Top 3 peak-hour explanations
- **Status:** `PASS`
- **1. Evidence:** `src/explainer.py` (`explain_day`, lines 403–449, 496–520); `tests/test_bikeshare_planner.py` (`test_05`).
- **2. What you tested:** Ran `test_05` verifying `3` peak hours and non-empty reason lists across all `28 × 2` runs.
- **3. Actual result:** `ok`.
- **4. What needs fixing:** Nothing.

### C3. Quantified reasons
- **Status:** `PASS`
- **1. Evidence:** `src/explainer.py` (`_round_rentals`, `_qty_phrase`, `_describe_group_reason`, lines 107–276).
- **2. What you tested:** Inspected generated explanations in `app.py` and `test_05`.
- **3. Actual result:** Every reason quantifies rental changes and real-unit values (`°C`, `%`, `km/h`, counts).
- **4. What needs fixing:** Nothing.

### C4. Explanations genuinely derived from model behavior
- **Status:** `PASS`
- **1. Evidence:** `src/explainer.py` (`compute_group_counterfactuals_24h`, lines 327–343; `explain_day`); `src/models.py` (`tree_shap`); `artifacts/evaluation_summary.json`.
- **2. What you tested:** Verified `shap_max_additivity_error = 1.82e-12` (`test_05`) and exact counterfactual sensitivity matching `HistGBDT` (`test_06`).
- **3. Actual result:** `ok`.
- **4. What needs fixing:** Nothing.

### C5. Explanations update when changing models
- **Status:** `PASS`
- **1. Evidence:** `app.py` (lines 163–181); `src/explainer.py` (`explain_day`); `tests/test_bikeshare_planner.py` (`test_07_model_switching`).
- **2. What you tested:** Ran `test_07` verifying all `28/28` days differ across `day_summary`, `day_reasons`, and `pred_24` when switching `HistGBDT` <-> `Baseline`.
- **3. Actual result:** `ok`.
- **4. What needs fixing:** Nothing.

### C6. Baseline has its own faithful explanation
- **Status:** `PASS`
- **1. Evidence:** `src/explainer.py` (`explain_day` lines 463–530; `_assess_uncertainty` lines 180–200; `run_counterfactual_check` lines 555–577).
- **2. What you tested:** Verified Baseline mode in `test_05`, `test_07`, and `AppTest` (`test_09`).
- **3. Actual result:** `ok`.
- **4. What needs fixing:** Nothing.

### C7. Unusual days trigger uncertainty warnings
- **Status:** `PASS`
- **1. Evidence:** `src/explainer.py` (`compute_pretest_stats`, `_assess_uncertainty`, lines 68–95, 138–202); `tests/test_bikeshare_planner.py` (`test_08_uncertainty_warnings`).
- **2. What you tested:** Verified all 28 test days under refined OOD thresholds (`holiday`, bottom-3% cold, top-2% wind, `< 62%` or `> 150%` 7-day demand shift, and `11 PM` active precipitation with cold/soft demand) via `task-312` and `test_08`.
- **3. Actual result:** `8/28` genuinely disrupted/extreme days flagged (`Dec 10, 23, 24, 25 [Holiday], 26, 27, 29, 31`); `0` false alerts on routine December days (`Dec 5, 8, 17, 18` confirmed in `test_08`). *(Note: Sudden storms not preceded by evening weather shifts such as Dec 9 remain inherently unforeseeable without day-D weather forecasts, documented in `explanation_writeup.md`.)*
- **4. What needs fixing:** Nothing.

### C8. No leakage in explanation generation
- **Status:** `PASS`
- **1. Evidence:** `src/explainer.py` (`get_comparable_days`, `_assess_uncertainty`, `_describe_group_reason`); `tests/test_bikeshare_planner.py` (`test_03`, `test_05`).
- **2. What you tested:** Verified strictly `< D` comparable days (`test_05`), strictly `<= D-1 23:00` weather inputs (`test_03`), and zero raw technical column identifiers in operator text (`test_05`).
- **3. Actual result:** `ok`.
- **4. What needs fixing:** Nothing.

### C9. Factor perturbation validation demonstrates cited reasons actually affect predictions
- **Status:** `PASS`
- **1. Evidence:** `src/explainer.py` (`run_counterfactual_check`, lines 545–601; `compute_group_counterfactuals_24h`); `run_pipeline.py` (lines 321–350); `tests/test_bikeshare_planner.py` (`test_06_counterfactual_direction_and_magnitude_all_168`).
- **2. What you tested:** Ran `run_pipeline.py` and `test_06` testing all `28 × 6 = 168` interactive counterfactual cases using pure `X_typ` substitutions (zero hardcoded perturbations).
- **3. Actual result:** **168/168 (100.0%)** directional agreement, max magnitude discrepancy **`1.42e-12`**, Pearson **`r = 1.0000`**.
- **4. What needs fixing:** Nothing.

---

## D. Streamlit App

### D1–D8. All 8 required Streamlit components
- **Status:** `PASS` (all 8 items: Date picker, 24h Actual vs. Predicted chart, Model selector, Top 3 peak-hour table, MAE & RMSE summary, Plain-language explanation panel, Operator recommendation, and Model comparison & tuning view)
- **1. Evidence:** `app.py` (lines 132–379); `tests/test_bikeshare_planner.py` (`test_09_pipeline_reproducibility_and_app`).
- **2. What you tested:** Executed `AppTest` across dates (`2012-12-18`, `2012-12-25`), counterfactual factor selections (`Public holiday & workday status`), and model switches (`HistGBDT` <-> `Baseline`), plus live headless server check (`python -m streamlit run app.py --server.port 8511`).
- **3. Actual result:** `test_09` passed with `0` exceptions; live server returned `HTTP 200 ok` on `/_stcore/health` and `/`.
- **4. What needs fixing:** Nothing.

---

## E. Submission

### E1. README
- **Status:** `PARTIAL`
- **1. Evidence:** `README.md` (lines 1–88).
- **2. What you tested:** Verified all run instructions, test commands, leakage documentation, and metric tables against `evaluation_summary.json` and `tests/`.
- **3. Actual result:** Accurate and synchronized with code and artifacts, **except** line 7 still contains the placeholder `- **Demo Video Link:** [Add MP4 file path or unlisted Loom/YouTube link here]` awaiting manual recording.
- **4. What needs fixing:** Insert the actual MP4 path or unlisted Loom/YouTube link once recorded.

### E2. requirements.txt
- **Status:** `PASS`
- **1. Evidence:** `requirements.txt` (lines 1–5).
- **2. What you tested:** Verified inside `.venv` via `run_pipeline.py`, `unittest`, and live `python -m streamlit run app.py`.
- **3. Actual result:** All dependencies resolve cleanly (`--system-site-packages` documented in `README.md` for Windows Smart App Control).
- **4. What needs fixing:** Nothing.

### E3. One-page explanation methodology document
- **Status:** `PASS`
- **1. Evidence:** `explanation_writeup.md` (lines 1–33).
- **2. What you tested:** Inspected and cross-checked every metric against `artifacts/evaluation_summary.json`.
- **3. Actual result:** Accurately reflects past-only operational weather, counterfactual-aligned `X_typ` explanations, within-day TreeSHAP (`1.82e-12`), OOD uncertainty thresholds (`8/28`), limitations, and `168/168` (`1.42e-12`, `r = 1.0000`) validation.
- **4. What needs fixing:** Nothing.

### E4. 3–5 minute demo video
- **Status:** `FAIL`
- **1. Evidence:** Workspace directory listing.
- **2. What you tested:** Verified no `.mp4` video file exists (per user instruction, user will record manually after reviewing the final application).
- **3. Actual result:** Missing (intentionally deferred to user).
- **4. What needs fixing:** User to record 3–5 minute screen capture with voice-over covering items 1–6 in `problemstatement.md`.

### E5. README contains demo video link
- **Status:** `FAIL`
- **1. Evidence:** `README.md` line 7 placeholder.
- **2. What you tested:** Inspected `README.md`.
- **3. Actual result:** Placeholder text awaiting user's recorded video link.
- **4. What needs fixing:** Replace placeholder with real video path or unlisted URL after recording.

---

## Testing & Verification Summary

| Check | Status | Actual Observed Evidence |
|---|---|---|
| Run all available tests | `PASS` | `.\.venv\Scripts\python.exe -m unittest discover -s tests -v`: **9/9 tests `OK` in `60.98s`**. |
| Run forecasting pipeline | `PASS` | `.\.venv\Scripts\python.exe -u run_pipeline.py`: completed in `326.03s` (`5m28s`, exit code `0`); generated fresh `artifacts/model_bundle.pkl` and `artifacts/evaluation_summary.json`. |
| Every test-period day has 24 forecasts | `PASS` | Verified in `test_04_all_28_rolling_forecast_days`: `28/28` days have `24` non-NaN non-negative predictions for Baseline, Seasonal AR, and HistGBDT. |
| Missing values & duplicate timestamps | `PASS` | Verified in `test_01_data_integrity`: `17,544`-hour continuous grid, `0` duplicates, `0` operational nulls. |
| Runtime on CPU | `PASS` | `HistGBDT` train + 28-day forecast = `16.81s`; full tuning + evaluation + ablation + TreeSHAP + 168 counterfactuals = `326.03s` (`< 10 min`). |
| Explanations update when switching models | `PASS` | Verified in `test_07_model_switching` (`28/28` days differ) + `test_09` (`AppTest`) + live `python -m streamlit run app.py` (`HTTP 200 ok`). |

---

## Overall Completion Assessment

- **Verified Completion Percentage:** **92.6%** across the 34 checklist items in Sections A–E (`31 PASS`, `1 PARTIAL`, `2 FAIL`, weighting `PASS=1`, `PARTIAL=0.5`, `FAIL=0`), or **92.9%** across all **35 items** including the automated in-repo test suite (`32 PASS`, `1 PARTIAL`, `2 FAIL`).
- **Technical / Code Readiness:** **100% (`30/30` items `PASS` across Model Comparison, Data Leakage, Explainability, Streamlit App, `requirements.txt`, `explanation_writeup.md`, and `tests/`)**.
- **Remaining Manual Deliverables (Blocking 100% Submission):**
  1. Record the 3–5 minute voice-over demo video (`E4`).
  2. Insert the MP4 path or unlisted Loom/YouTube link into `README.md` (`E1`, `E5`).
