# Final Pre-Submission Review & Checklist

**Project:** Bike-Share Demand Planner with Explainable Forecasts  
**Review Status:** **92.6%** complete across the 34 checklist items in [PROJECT_AUDIT.md](file:///d:/bikeshare/PROJECT_AUDIT.md) Sections A–E (`31 PASS`, `1 PARTIAL`, `2 FAIL`), or **92.9%** across all 35 items including the automated test suite (`32 PASS`, `1 PARTIAL`, `2 FAIL`).  
**Technical Implementation Status:** **100% of engineering, modeling, leakage, explainability, testing, and Streamlit UI requirements are verified `PASS`.** Overall submission is **not yet 100% complete** solely because the manual demo video and its `README.md` link remain pending.

---

## Audit Summary of Remaining Non-PASS Items

From [PROJECT_AUDIT.md](file:///d:/bikeshare/PROJECT_AUDIT.md):
- **Exact Remaining `PARTIAL` Requirement:**
  - **`E1` — `README.md`** ([README.md](file:///d:/bikeshare/README.md#L7)): Complete and accurate except line 7 still contains the placeholder `[Add MP4 file path or unlisted Loom/YouTube link here]`.
- **Remaining `FAIL` Items (Exclusively Demo Video Related):**
  - **`E4` — 3–5 minute demo video:** Not yet recorded (manual user task).
  - **`E5` — `README.md` contains demo video link:** Placeholder text only until the video is recorded and linked.
- **No other `PARTIAL` or `FAIL` items exist** across Sections A, B, C, D, or Automated Testing.

---

## Verified Completed Requirements (Freshly Checked)

1. **Automated Test Suite (`9/9` Passing):** Executed `.\.venv\Scripts\python.exe -m unittest discover -s tests -v` (`Ran 9 tests in 62.138s — OK`, exit code `0`) covering data integrity (`17,544`-hour continuous grid, `0` duplicates, `0` operational nulls), train/test separation (`28` test days `2012-12-04`–`2012-12-31`, `VAL_FOLDS < 2012-12-04`), zero future leakage, `28 × 24` rolling predictions across all 3 models, plain-language & TreeSHAP faithfulness (`1.82e-12` additivity residual), all `168` counterfactuals, model switching, uncertainty alerts, and Streamlit `AppTest`.
2. **All 168 Counterfactual Checks (`168/168` Passing):** Verified both via `test_06_counterfactual_direction_and_magnitude_all_168` and [artifacts/evaluation_summary.json](file:///d:/bikeshare/artifacts/evaluation_summary.json) (`tested_cases = 168`, `directional_agreements = 168`, `100.0%`, `max_magnitude_discrepancy = 1.42e-12`, `pearson_correlation = 1.0`).
3. **Artifact & Metric Consistency:** Confirmed `artifacts/model_bundle.pkl` and [artifacts/evaluation_summary.json](file:///d:/bikeshare/artifacts/evaluation_summary.json) match [README.md](file:///d:/bikeshare/README.md), [explanation_writeup.md](file:///d:/bikeshare/explanation_writeup.md), and [app.py](file:///d:/bikeshare/app.py):
   - `Same Hour Last Week (Baseline)`: **MAE = `62.88`**, **RMSE = `110.18`**, CPU time = `0.002s`
   - `Seasonal AR: (1-B^24) AR(1,2,24,168)`: **MAE = `50.54`**, **RMSE = `76.98`**, CPU time = `0.020s`
   - `HistGBDT (Calendar + Lags + Past-Only Weather <= D-1 23:00)`: **MAE = `47.87`**, **RMSE = `77.43`**, CPU time = `16.81s` (`-23.9%` MAE vs. baseline)
   - Full pipeline CPU runtime: `326.03s` (`5m28s`, `< 10 min`).
4. **Model Comparison Table & Weather Ablation in App:** Confirmed rendered Tab 2 markdown includes all 3 approaches plus the 3-regime weather ablation (`Strict past-only weather`: Val `50.86` / Test `47.87` [deployed]; `Simulated 6h-block forecast scenario`: Val `44.58` / Test `39.62` [comparison only]; `Oracle actual hourly weather`: Val `41.56` / Test `35.71` [comparison only, never deployed]).
5. **Clean Streamlit Startup:** Launched `python -m streamlit run app.py --server.headless true --server.port 8512`; confirmed `/_stcore/health` returned `200 ok` and `/` returned `200` with clean startup logs.
6. **README Setup & Zero Undocumented Manual Steps:** Verified `.\.venv\Scripts\python.exe -m pip install --dry-run -r requirements.txt` satisfies all 5 dependencies (`numpy`, `polars`, `matplotlib`, `streamlit`, `requests`). `data/hour.csv` auto-downloads via `src/data.py::ensure_dataset` if absent, precomputed `artifacts/` are already included and regenerable via `python run_pipeline.py`, and all commands in [README.md](file:///d:/bikeshare/README.md) run cleanly without edits.
7. **Methodology Write-Up Complete:** Verified [explanation_writeup.md](file:///d:/bikeshare/explanation_writeup.md) (~1 page) documents forecast-time legitimacy, counterfactual-aligned `X_typ` attribution + TreeSHAP peak structure, pre-test OOD uncertainty thresholds (`8/28` days flagged), 3 explicit limitations, and `168/168` validation results.

---

## Remaining Manual Tasks

1. **Launch the app locally** from `d:\bikeshare`:
   ```powershell
   .\.venv\Scripts\python.exe -m python -m streamlit run app.py
   ```
2. **Record the 3–5 minute screen-capture demo video with voice-over** covering all requirements below.
3. **Update [README.md](file:///d:/bikeshare/README.md)** with the recorded MP4 path or unlisted video link.
4. *(Optional after inserting link)* Update `E1`, `E4`, `E5` in [PROJECT_AUDIT.md](file:///d:/bikeshare/PROJECT_AUDIT.md) to reflect final submission.

---

## Exact Demo Video Requirements (from [problemstatement.md](file:///d:/bikeshare/problemstatement.md))

- **Recording Format:**
  - Screen recording with voice-over (face camera optional); must show the **running web app**, not slides.
  - **Length:** **3 to 5 minutes** (strictly $\le$ 5 minutes; content beyond 5 minutes may not be reviewed).
  - **Delivery:** MP4 file or unlisted/private link (e.g., Loom or YouTube) added to `README.md`.
  - **Resolution & Fidelity:** Must be the exact submitted code/app runnable from `README.md`, with text clearly readable at normal video resolution.
- **Required Topics (in any order):**
  1. **Normal day** (recommended date: `2012-12-18` or `2012-12-05`): show predicted vs. actual 24-hour chart, top 3 peak hours table, and read through the day-level + peak-hour explanation panel, explaining what each reason means for operations.
  2. **Model switch:** switch the model selector to `Baseline (Same Hour Last Week)` and show how the forecast chart, 28-day MAE/RMSE summary (`47.87/77.43` -> `62.88/110.18`), and explanation panel change.
  3. **Unusual day** (recommended dates: `2012-12-25` [Christmas public holiday], `2012-12-26` [post-Christmas storm disruption], or `2012-12-10` [post-storm Monday with 11 PM precipitation]): show the lower-confidence warning banner, why the model flagged it, and how it interprets errors/uncertainty.
  4. **Model comparison view:** open the `Model Comparison & Tuning` tab, walk through the 3-model comparison table + tuning settings, and state why `HistGBDT` (Past-Only Weather) was selected (accuracy, speed, simplicity, and zero future leakage).
  5. **Explanation check:** use the `Verify Explanation Faithfulness (Live Counterfactual Check)` widget on a cited factor (e.g., `Public holiday & workday status` on `2012-12-25` or `Recent ridership momentum`) to show the live model shift matches the explanation's claim.
  6. **Leakage statement (~30 seconds):** explain that forecasts are issued at `11:00 PM` the night before using only tomorrow's calendar schedule, historical demand lags `>= 24h`, and past-only weather up to `11:00 PM` yesterday (excluding day-$D$ observed weather, `atemp`, `casual`/`registered`, and intra-day lags `1h–23h`), pointing to the 3-regime weather ablation table.

---

## Exact `README.md` Changes Needed

Replace line 7 of [README.md](file:///d:/bikeshare/README.md#L7):
- **Current:**
  ```markdown
  - **Demo Video Link:** `[Add MP4 file path or unlisted Loom/YouTube link here]`
  ```
- **Replace with:** either a relative MP4 path in the repo (e.g., `[demo_video.mp4](demo_video.mp4)`) or your unlisted Loom/YouTube URL (e.g., `[Watch 4-Minute Demo Video](https://...)`).

---

## Remaining Risks to Watch

1. **Demo video length & clarity:** Exceeding 5:00 risks incomplete review; rehearse transitions between `2012-12-18`, `2012-12-25`, Baseline switch, counterfactual dropdown, and Tab 2 to stay within ~3:30–4:30.
2. **Explaining sudden unannounced weather drops (`2012-12-09`):** Because the deployed operational model uses strictly `<= 11:00 PM` yesterday weather (`0%` future leakage), a sudden storm on `2012-12-09` following a mild Saturday is not flagged in advance and overpredicts—be ready to highlight this trade-off via the weather ablation table (`Past-Only 47.87` vs. `6h Forecast Scenario 39.62`) if asked during review.
3. **Windows PowerShell environment quirks for graders:**
   - If a reviewer runs PowerShell with `Restricted` execution policy, `.\.venv\Scripts\Activate.ps1` may require `Set-ExecutionPolicy -Scope Process Bypass` or calling `.\.venv\Scripts\python.exe` directly.
   - On fresh Windows 11 machines with Smart App Control enabled and *without* pre-trusted global `polars`/`matplotlib` wheels, newly downloaded unsigned `cp314` binaries may be blocked (Linux/macOS or standard Windows environments install directly via `pip install -r requirements.txt`).
