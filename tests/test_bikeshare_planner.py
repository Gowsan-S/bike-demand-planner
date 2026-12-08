"""Comprehensive QA test suite covering data, leakage, models, explanations, and UI."""

from __future__ import annotations

import datetime as dt
import json
import pickle
import re
import unittest
from pathlib import Path

import numpy as np
import polars as pl
from streamlit.testing.v1 import AppTest

from src.data import (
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
    DRIVER_GROUPS,
    explain_day,
    get_comparable_days,
    run_counterfactual_check,
)
from src.models import HistGBDTRegressor, SameHourLastWeekBaseline, SeasonalARModel


class TestBikeSharePlanner(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.df = load_prepared_data("data")
        cls.test_df = cls.df.filter(pl.col("dteday") >= TEST_START_DATE).sort("dt")
        cls.test_days = sorted(cls.test_df["dteday"].unique().to_list())
        with open(Path("artifacts/model_bundle.pkl"), "rb") as f:
            cls.bundle = pickle.load(f)
        with open(Path("artifacts/evaluation_summary.json"), "r", encoding="utf-8") as f:
            cls.summary = json.load(f)

    def test_01_data_integrity(self) -> None:
        """Continuous 2011-2012 hourly grid with zero duplicates and zero operational nulls."""
        self.assertEqual(self.df.height, 17544)
        self.assertEqual(self.df.group_by("dt").len().filter(pl.col("len") > 1).height, 0)
        self.assertEqual(self.df.group_by(["dteday", "hr"]).len().filter(pl.col("len") > 1).height, 0)
        null_in_test = (
            self.test_df.select(OPERATIONAL_FEATURES).null_count().sum_horizontal()[0]
        )
        self.assertEqual(int(null_in_test), 0)

    def test_02_train_test_separation(self) -> None:
        """Last 28 days are exclusively held out; validation folds precede test period."""
        self.assertEqual(TEST_START_DATE, "2012-12-04")
        self.assertEqual(len(self.test_days), 28)
        self.assertEqual(self.test_days[0], "2012-12-04")
        self.assertEqual(self.test_days[-1], "2012-12-31")
        for vs, ve in VAL_FOLDS:
            self.assertLessEqual(vs, ve)
            self.assertLess(ve, TEST_START_DATE)

    def test_03_no_forecast_leakage(self) -> None:
        """Operational features contain zero future rentals or day-D weather observations."""
        forbidden_cols = {
            "cnt",
            "casual",
            "registered",
            "atemp",
            "instant",
            "temp_obs",
            "hum_obs",
            "wind_obs",
            "ws_obs",
            "temp_fcst",
            "hum_fcst",
            "wind_fcst",
            "ws_fcst",
        }
        self.assertTrue(forbidden_cols.isdisjoint(set(OPERATIONAL_FEATURES)))
        # Verify exact lag alignment across continuous hourly grid
        cnt = self.df["cnt"].to_numpy()
        self.assertTrue(np.allclose(self.df["lag_24"].to_numpy()[24:], cnt[:-24]))
        self.assertTrue(np.allclose(self.df["lag_168"].to_numpy()[168:], cnt[:-168]))
        # Verify yest_temp on day D matches day D-1 mean temp_obs (zero day-D leakage)
        daily = self.df.group_by("dteday", maintain_order=True).agg(
            [
                pl.col("temp_obs").mean().alias("dt_obs"),
                pl.col("yest_temp").first().alias("yt"),
            ]
        )
        self.assertTrue(np.allclose(daily["yt"].to_numpy()[1:], daily["dt_obs"].to_numpy()[:-1]))
        # Ensure oracle and synthetic scenario are distinct from deployed operational features
        self.assertNotEqual(OPERATIONAL_FEATURES, FORECAST_SCENARIO_FEATURES)
        self.assertNotEqual(OPERATIONAL_FEATURES, ORACLE_WEATHER_FEATURES)

    def test_04_all_28_rolling_forecast_days(self) -> None:
        """All 28 test days receive exactly 24 valid non-NaN predictions across all 3 models."""
        cnt_all = self.df["cnt"].to_numpy()
        dteday_all = self.df["dteday"].to_numpy()
        baseline = SameHourLastWeekBaseline()
        sar: SeasonalARModel = self.bundle["sar_model"]
        gbdt: HistGBDTRegressor = self.bundle["gbdt_model"]

        for d in self.test_days:
            ddf = self.test_df.filter(pl.col("dteday") == d).sort("hr")
            self.assertEqual(ddf.height, 24)
            self.assertEqual(ddf["hr"].to_list(), list(range(24)))

            p_base = baseline.predict_from_array(ddf["lag_168"].to_numpy())
            idx0 = int(np.where(dteday_all == d)[0][0])
            p_sar = sar.forecast_24h(cnt_all[:idx0])
            p_gbdt = gbdt.predict(ddf.select(OPERATIONAL_FEATURES).to_numpy())

            for preds in (p_base, p_sar, p_gbdt):
                self.assertEqual(len(preds), 24)
                self.assertFalse(np.any(np.isnan(preds)))
                self.assertTrue(np.all(preds >= 0.0))

    def test_05_explanation_faithfulness_and_plain_language(self) -> None:
        """TreeSHAP additivity holds to machine precision and operator text avoids raw column names."""
        self.assertLess(self.summary["faithfulness_summary"]["shap_max_additivity_error"], 1e-9)
        raw_identifiers = [
            c
            for c in OPERATIONAL_FEATURES
            if c not in {"holiday", "season", "weekday"}
        ] + ["hum", "atemp", "weathersit", "cnt", "dteday", "yest_max_wind", "temp_fcst", "hum_fcst", "wind_fcst", "ws_fcst"]
        forbidden_tokens = re.compile(
            r"\b(" + "|".join(re.escape(c) for c in raw_identifiers) + r")\b"
        )
        for d in self.test_days:
            comp = get_comparable_days(self.df, d, n_days=12)
            self.assertEqual(len(comp), 12)
            self.assertTrue(all(c < d for c in comp))
            for mode in ("HistGBDT", "Baseline"):
                exp = explain_day(
                    d,
                    mode,
                    self.df,
                    self.bundle["pretest_stats"],
                    self.bundle["gbdt_model"],
                    self.bundle["precomputed_shap"],
                    self.bundle["precomputed_pred"],
                )
                self.assertTrue(bool(exp["day_summary"].strip()))
                self.assertGreaterEqual(len(exp["day_reasons"]), 1)
                self.assertEqual(len(exp["peak_explanations"]), 3)
                for p in exp["peak_explanations"]:
                    self.assertGreaterEqual(len(p["reasons"]), 1)
                text = " ".join(
                    [exp["day_summary"], exp["recommendation"]]
                    + exp["day_reasons"]
                    + exp["uncertainty_reasons"]
                    + [p["headline"] + " " + " ".join(p["reasons"]) for p in exp["peak_explanations"]]
                )
                self.assertEqual(forbidden_tokens.findall(text), [])

    def test_06_counterfactual_direction_and_magnitude_all_168(self) -> None:
        """All 28 test days x 6 controllable drivers = 168 counterfactuals match direction and magnitude."""
        self.assertEqual(len(DRIVER_GROUPS), 8)
        total = 0
        for d in self.test_days:
            exp = explain_day(
                d,
                "HistGBDT",
                self.df,
                self.bundle["pretest_stats"],
                self.bundle["gbdt_model"],
                self.bundle["precomputed_shap"],
                self.bundle["precomputed_pred"],
            )
            comp = get_comparable_days(self.df, d, n_days=12)
            for drv in CONTROLLABLE_DRIVERS:
                total += 1
                claimed = exp["group_day_delta"][drv]
                cf = run_counterfactual_check(
                    d,
                    drv,
                    "HistGBDT",
                    self.df,
                    self.bundle["gbdt_model"],
                    comp,
                    claimed,
                    exp["pred_24"],
                )
                self.assertTrue(cf["direction_match"], f"Direction mismatch on {d} {drv}: {cf}")
                self.assertAlmostEqual(cf["claimed_effect"], cf["actual_model_effect"], places=8)
        self.assertEqual(total, 168)

    def test_07_model_switching(self) -> None:
        """Switching between HistGBDT and Baseline updates forecasts and explanations on all 28 days."""
        for d in self.test_days:
            eg = explain_day(
                d,
                "HistGBDT",
                self.df,
                self.bundle["pretest_stats"],
                self.bundle["gbdt_model"],
                self.bundle["precomputed_shap"],
                self.bundle["precomputed_pred"],
            )
            eb = explain_day(
                d,
                "Baseline",
                self.df,
                self.bundle["pretest_stats"],
                self.bundle["gbdt_model"],
                self.bundle["precomputed_shap"],
                self.bundle["precomputed_pred"],
            )
            self.assertNotEqual(eg["day_summary"], eb["day_summary"])
            self.assertNotEqual(eg["day_reasons"], eb["day_reasons"])
            self.assertFalse(np.allclose(eg["pred_24"], eb["pred_24"]))

    def test_08_uncertainty_warnings(self) -> None:
        """Genuinely unusual holiday/disruption days trigger warnings; routine days do not."""
        must_flag = ["2012-12-10", "2012-12-23", "2012-12-24", "2012-12-25", "2012-12-26", "2012-12-31"]
        must_not_flag = ["2012-12-05", "2012-12-08", "2012-12-17", "2012-12-18"]
        for d in must_flag:
            exp = explain_day(
                d,
                "HistGBDT",
                self.df,
                self.bundle["pretest_stats"],
                self.bundle["gbdt_model"],
                self.bundle["precomputed_shap"],
                self.bundle["precomputed_pred"],
            )
            self.assertTrue(exp["low_confidence"], f"Missed uncertainty warning on {d}")
        for d in must_not_flag:
            exp = explain_day(
                d,
                "HistGBDT",
                self.df,
                self.bundle["pretest_stats"],
                self.bundle["gbdt_model"],
                self.bundle["precomputed_shap"],
                self.bundle["precomputed_pred"],
            )
            self.assertFalse(exp["low_confidence"], f"False uncertainty warning on {d}: {exp['uncertainty_reasons']}")

    def test_09_pipeline_reproducibility_and_app(self) -> None:
        """Saved metrics reproduce cleanly and Streamlit AppTest renders all views without error."""
        test_obs = self.test_df.filter(pl.col("was_observed"))
        b_m = compute_metrics(
            test_obs["cnt"].to_numpy(),
            SameHourLastWeekBaseline().predict_from_array(test_obs["lag_168"].to_numpy()),
        )
        g_preds = self.bundle["gbdt_model"].predict(test_obs.select(OPERATIONAL_FEATURES).to_numpy())
        g_m = compute_metrics(test_obs["cnt"].to_numpy(), g_preds)

        self.assertAlmostEqual(b_m["mae"], self.summary["model_comparison"][0]["mae"], places=6)
        self.assertAlmostEqual(g_m["mae"], self.summary["model_comparison"][2]["mae"], places=6)

        app_path = str(Path(__file__).resolve().parent.parent / "app.py")
        at = AppTest.from_file(app_path).run(timeout=30)
        self.assertEqual(len(at.exception), 0)
        at.date_input[0].set_value(dt.date(2012, 12, 25)).run(timeout=30)
        self.assertEqual(len(at.exception), 0)
        self.assertEqual(len(at.warning), 1)
        explain_btn = [b for b in at.sidebar.button if b.label == "Explanation"][0]
        explain_btn.click().run(timeout=30)
        self.assertEqual(len(at.exception), 0)
        at.selectbox[0].set_value("Public holiday & workday status").run(timeout=30)
        self.assertEqual(len(at.exception), 0)
        at.radio[0].set_value("Simple Repeat (Same Hour Last Week)").run(timeout=30)
        self.assertEqual(len(at.exception), 0)

    def test_10_ui_redesign_controls_and_comparison(self) -> None:
        """Multi-page Bike Demand Planner renders plain-English nav, Plotly charts, what-if checks, and safety checks."""
        app_path = str(Path(__file__).resolve().parent.parent / "app.py")
        at = AppTest.from_file(app_path).run(timeout=30)
        self.assertEqual(len(at.exception), 0)
        self.assertEqual(len(at.warning), 0)

        # Page 1: Rolling Forecast
        df_md = "\n".join(m.value for m in at.markdown)
        for token in [
            "Bike Demand Planner",
            "Rolling Forecast",
            "Bikes Needed Tomorrow",
            "Forecast Total",
            "Actually Rented",
            "Avg. Miss / Hour (MAE)",
            "Big-Miss Score (RMSE)",
            "Top 3 Busiest Hours",
            "What Crews Should Do Tomorrow",
            "When Riders Show Up",
            "When to Move Bikes",
            "Crew Size Needed",
            "How Sure This Plan Is",
        ]:
            self.assertIn(token, df_md, f"Missing Rolling Forecast text: {token}")
        self.assertNotIn("For the Whole Day", df_md)

        plotly_nodes = list(at.get("plotly_chart"))
        self.assertEqual(len(plotly_nodes), 1)
        spec = json.loads(plotly_nodes[0].proto.spec)
        self.assertEqual(len(spec["data"][0]["x"]), 24)
        self.assertEqual(spec["data"][0]["x"][0], 0.5)
        self.assertEqual(spec["data"][0]["x"][-1], 23.5)
        self.assertEqual(len(spec["layout"]["xaxis"]["ticktext"]), 25)
        self.assertIn("12 PM", spec["layout"]["xaxis"]["ticktext"])
        self.assertIn("11:00 PM – 12:00 AM", spec["data"][0]["customdata"][-1][0])
        ann_texts = [a.get("text", "") for a in spec["layout"].get("annotations", [])]
        self.assertIn("11 PM–12 AM", ann_texts)

        # Christmas Day triggers less-certain badge and single warning
        at.date_input[0].set_value(dt.date(2012, 12, 25)).run(timeout=30)
        self.assertEqual(len(at.exception), 0)
        self.assertEqual(len(at.warning), 1)
        self.assertIn("LESS CERTAIN", "\n".join(m.value for m in at.markdown))

        # Page 2: Model Comparison
        self.assertEqual(at.radio[0].options[0], "Smart Forecast")
        [b for b in at.sidebar.button if b.label == "Model Comparison"][0].click().run(timeout=30)
        self.assertEqual(len(at.exception), 0)
        mp_md = "\n".join(m.value for m in at.markdown)
        for token in ["Model Comparison", "HistGBDT", "Seasonal AR", "average absolute error of 47.87 bikes per hour", "50.54", "62.88", "76.98", "77.43", "Weather Allowed"]:
            self.assertIn(token, mp_md, f"Missing Model Comparison text: {token}")
        self.assertGreaterEqual(len(at.get("plotly_chart")), 3)

        # Page 3: Explanation & What-If Check
        [b for b in at.sidebar.button if b.label == "Explanation"][0].click().run(timeout=30)
        self.assertEqual(len(at.exception), 0)
        ex_md = "\n".join(m.value for m in at.markdown)
        for token in [
            "Why Tomorrow Is Higher or Lower",
            "Extra Effect When Factors Overlap",
            "Peak #1",
            "Try Changing One Factor (What-If Check)",
            "Moved the Same Way:",
            "Exact Number Match:",
            "VERIFIED",
            "What We Changed:",
        ]:
            self.assertIn(token, ex_md, f"Missing Explanation text: {token}")
        exp_labels = [e.label for e in at.get("expander")]
        self.assertIn("Why the 3 Busiest Hours Stand Out", exp_labels)
        self.assertEqual(len(at.get("plotly_chart")), 2)

        # Switch method cleanly on Explanation page -> updates summary & keeps what-if verified
        at.radio[0].set_value("Simple Repeat (Same Hour Last Week)").run(timeout=30)
        self.assertEqual(len(at.exception), 0)
        ex_base_md = "\n".join(m.value for m in at.markdown)
        self.assertIn("VERIFIED", ex_base_md)
        self.assertNotEqual(ex_md, ex_base_md)

        # Unusual day (Christmas 2012-12-25) explicitly explains why forecast is less reliable on Explanation page
        at.date_input[0].set_value(dt.date(2012, 12, 25)).run(timeout=30)
        self.assertEqual(len(at.exception), 0)
        self.assertIn("Forecast Is Less Reliable Today", "\n".join(m.value for m in at.markdown))

        # Page 4: Safety & Accuracy Check
        [b for b in at.sidebar.button if b.label == "Safety &amp; Accuracy Check" or "Safety" in b.label][0].click().run(timeout=30)
        self.assertEqual(len(at.exception), 0)
        val_md = "\n".join(m.value for m in at.markdown)
        for token in ["168/168", "28/28 days", "Exact Match", "Zero Gap", "Trust &amp; Fairness Checklist"]:
            self.assertIn(token, val_md, f"Missing Safety Check text: {token}")
        self.assertEqual(len(at.get("plotly_chart")), 1)


if __name__ == "__main__":
    unittest.main()
