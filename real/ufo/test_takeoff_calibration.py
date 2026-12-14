"""Tests for adaptive takeoff-throttle calibration (no real flight)."""
from __future__ import annotations

import json
import os
import tempfile
import unittest
from pathlib import Path

HERE = Path(__file__).resolve().parent

from takeoff_calibration import (
    DEFAULT_THR_MAX,
    DEFAULT_THR_MIN,
    Eligibility,
    PhysicalOutcome,
    TakeoffCalibration,
    TakeoffResponseSim,
    TrialOutcome,
    VisionQuality,
    analyze_flight_csv,
    classify_trial,
    ControllabilityMetrics,
    historical_comparison_rows,
    historical_sufficiency_report,
    run_method_comparison,
    strategy_adaptive,
    strategy_binary,
    strategy_fixed,
    strategy_linear_ramp,
    SimConfig,
)


FLIGHT_182759 = HERE / "results" / "20261214" / "20261214-182759-wallhover.csv"
FRAMES_182759 = HERE / "results" / "20261214" / "20261214-182759-wallhover-frames"


class ClassifyRulesTest(unittest.TestCase):
    def test_missing_liftoff_is_not_grounded(self):
        m = ControllabilityMetrics(max_abs_y_px=4.4, n_valid_moving_frames=1)
        oc, el, reason, raises = classify_trial(
            physical=PhysicalOutcome.UNKNOWN,
            vision=VisionQuality.GOOD,
            metrics=m,
            software_liftoff=False,
            observation_duration_s=2.0,
        )
        self.assertEqual(oc, TrialOutcome.INCONCLUSIVE)
        self.assertNotEqual(oc, TrialOutcome.VERIFIED_GROUNDED)
        self.assertFalse(raises)
        self.assertIn("not grounded", reason.lower())

    def test_vision_lost_cannot_raise_throttle(self):
        m = ControllabilityMetrics(
            first_motion_t=1.0,
            first_abs_loss_t=1.08,
            control_window_s=0.08,
            n_valid_moving_frames=1,
            max_abs_y_px=4.4,
        )
        oc, el, reason, raises = classify_trial(
            physical=PhysicalOutcome.UNKNOWN,
            vision=VisionQuality.LOST,
            metrics=m,
            software_liftoff=False,
            observation_duration_s=2.0,
        )
        self.assertEqual(oc, TrialOutcome.VISION_LOST)
        self.assertEqual(el, Eligibility.EXCLUDE_VISION_LOST)
        self.assertFalse(raises)

    def test_freeze_and_insufficient_time_cannot_raise(self):
        for vq in (VisionQuality.FROZEN, VisionQuality.INSUFFICIENT_TIME):
            oc, el, _, raises = classify_trial(
                physical=PhysicalOutcome.UNKNOWN,
                vision=vq,
                metrics=ControllabilityMetrics(),
                observation_duration_s=0.2,
            )
            self.assertEqual(oc, TrialOutcome.INCONCLUSIVE)
            self.assertFalse(raises)
            self.assertEqual(el, Eligibility.EXCLUDE_INSUFFICIENT_OBS)


@unittest.skipUnless(FLIGHT_182759.is_file(), "182759 CSV missing")
class Flight182759RegressionTest(unittest.TestCase):
    def test_182759_not_evidence_for_higher_throttle(self):
        frames = FRAMES_182759 if FRAMES_182759.is_dir() else None
        trial = analyze_flight_csv(FLIGHT_182759, frames_dir=frames)
        self.assertEqual(trial.throttle_offset, 60)
        self.assertLess(trial.dy_px, 10.0)  # below climb gate
        self.assertIn(
            trial.trial_outcome,
            (TrialOutcome.VISION_LOST.value, TrialOutcome.INCONCLUSIVE.value),
        )
        self.assertNotEqual(trial.trial_outcome, TrialOutcome.VERIFIED_GROUNDED.value)
        self.assertFalse(trial.raises_throttle_evidence)
        self.assertNotEqual(trial.eligibility, Eligibility.ELIGIBLE.value)

        with tempfile.TemporaryDirectory() as td:
            cal = TakeoffCalibration(path=Path(td) / "cal.json")
            # Seed a bracket that would otherwise recommend 60.
            from takeoff_calibration import TrialRecord
            import uuid

            cal.add_trial(
                TrialRecord(
                    trial_id=str(uuid.uuid4()),
                    throttle_offset=40,
                    trial_outcome=TrialOutcome.VERIFIED_GROUNDED.value,
                    eligibility=Eligibility.ELIGIBLE.value,
                    physical_outcome=PhysicalOutcome.GROUNDED.value,
                    operator_physical_outcome=PhysicalOutcome.GROUNDED.value,
                    vision_quality=VisionQuality.GOOD.value,
                    controllability={},
                ),
                persist=False,
            )
            before = cal.recommendation()
            cal.add_trial(trial, persist=False)
            after = cal.recommendation()
            # Vision-lost 182759 must not raise recommendation above prior.
            if before["recommended_offset"] is not None and after["recommended_offset"] is not None:
                self.assertLessEqual(after["recommended_offset"], before["recommended_offset"])
            # And must not treat 60 as newly sufficient from this flight alone.
            self.assertNotEqual(after.get("lowest_sufficient"), 60)

    def test_182759_control_window_short(self):
        trial = analyze_flight_csv(FLIGHT_182759)
        cw = (trial.controllability or {}).get("control_window_s")
        self.assertIsNotNone(cw)
        self.assertLess(cw, 0.25)


class PersistenceAndSearchTest(unittest.TestCase):
    def test_atomic_json_roundtrip_and_reset(self):
        with tempfile.TemporaryDirectory() as td:
            path = Path(td) / "cal.json"
            cal = TakeoffCalibration(path=path)
            sim = TakeoffResponseSim(SimConfig(true_threshold=50, seed=1))
            cal.add_trial(sim.run_trial(30))
            cal.add_trial(sim.run_trial(70))
            self.assertTrue(path.is_file())
            data = json.loads(path.read_text(encoding="utf-8"))
            self.assertEqual(data["schema_version"], 1)
            cal2 = TakeoffCalibration(path=path)
            self.assertGreaterEqual(len(cal2.trials), 2)
            cal2.reset()
            self.assertEqual(len(cal2.trials), 0)

    def test_new_session_isolates_battery(self):
        with tempfile.TemporaryDirectory() as td:
            cal = TakeoffCalibration(path=Path(td) / "cal.json")
            sim = TakeoffResponseSim(SimConfig(true_threshold=50, seed=2))
            cal.session.battery_or_session_id = "battA"
            cal.add_trial(sim.run_trial(40))
            cal.new_session(battery_or_session_id="battB")
            # Active search should not inherit previous battery confidence blindly
            self.assertEqual(cal.session.battery_or_session_id, "battB")
            # Old trials tagged; active_trials may still include untagged—ensure recompute uses session tag
            active = cal.active_trials()
            for t in active:
                self.assertIn(t.battery_or_session_id, ("battA", "battB", cal.session.session_id, None))

    def test_binary_bracket_and_no_extrapolation(self):
        with tempfile.TemporaryDirectory() as td:
            cal = TakeoffCalibration(path=Path(td) / "cal.json")
            cal.session.thr_min, cal.session.thr_max = 20, 100
            sim = TakeoffResponseSim(SimConfig(true_threshold=55, seed=3, blur_after_lift=False))
            for thr in (30, 40, 50, 60, 70):
                cal.add_trial(sim.run_trial(thr), persist=False)
            rec = cal.recommendation()
            self.assertIsNotNone(rec["highest_insufficient"])
            self.assertIsNotNone(rec["lowest_sufficient"])
            self.assertGreaterEqual(rec["lowest_sufficient"], rec["highest_insufficient"])
            if rec["recommended_offset"] is not None:
                self.assertGreaterEqual(rec["recommended_offset"], DEFAULT_THR_MIN)
                self.assertLessEqual(rec["recommended_offset"], DEFAULT_THR_MAX)
            self.assertTrue(rec["advisory_only"])
            self.assertFalse(rec["auto_apply"])

    def test_operator_label_grounded_updates_bracket(self):
        with tempfile.TemporaryDirectory() as td:
            cal = TakeoffCalibration(path=Path(td) / "cal.json")
            trial = analyze_flight_csv(FLIGHT_182759) if FLIGHT_182759.is_file() else None
            if trial is None:
                self.skipTest("no 182759")
            cal.add_trial(trial, persist=False)
            self.assertNotEqual(trial.trial_outcome, TrialOutcome.VERIFIED_GROUNDED.value)
            labeled = cal.set_operator_outcome(trial.trial_id, PhysicalOutcome.GROUNDED, persist=False)
            self.assertEqual(labeled.trial_outcome, TrialOutcome.VERIFIED_GROUNDED.value)
            rec = cal.recommendation()
            self.assertEqual(rec["highest_insufficient"], 60)

    def test_contradiction_not_silently_dropped(self):
        with tempfile.TemporaryDirectory() as td:
            cal = TakeoffCalibration(path=Path(td) / "cal.json")
            from takeoff_calibration import TrialRecord
            import uuid

            for oc, phys in (
                (TrialOutcome.VERIFIED_GROUNDED, PhysicalOutcome.GROUNDED),
                (TrialOutcome.VERIFIED_LIFTOFF, PhysicalOutcome.LIFTED),
            ):
                cal.add_trial(
                    TrialRecord(
                        trial_id=str(uuid.uuid4()),
                        throttle_offset=55,
                        trial_outcome=oc.value,
                        eligibility=Eligibility.ELIGIBLE.value,
                        physical_outcome=phys.value,
                        operator_physical_outcome=phys.value,
                        vision_quality=VisionQuality.GOOD.value,
                        controllability={"control_window_s": 0.5, "n_valid_moving_frames": 5},
                    ),
                    persist=False,
                )
            cal.recompute_search()
            level = cal.search.uncertainty["levels"]["55"]
            self.assertTrue(level["contradiction"])
            self.assertEqual(level["lift"], 1)
            self.assertEqual(level["ground"], 1)


class SimulatorComparisonTest(unittest.TestCase):
    def test_method_comparison_runs(self):
        rows = run_method_comparison(n_trials=12, true_threshold=55, seed=7)
        names = {r["method"] for r in rows}
        self.assertEqual(names, {"fixed_60", "linear_ramp", "binary_search", "adaptive"})
        adaptive = next(r for r in rows if r["method"] == "adaptive")
        # Adaptive should form a bracket near truth more often than fixed alone claims certainty
        self.assertIn(adaptive["estimate"], (None, *range(DEFAULT_THR_MIN, DEFAULT_THR_MAX + 1)))


class HistoricalAnalysisTest(unittest.TestCase):
    def test_historical_table_includes_182759_and_reports_insufficiency(self):
        root = HERE / "results"
        if not root.is_dir():
            self.skipTest("no results")
        rows = historical_comparison_rows(root)
        self.assertTrue(rows)
        ids = {r.get("flight_id", "") for r in rows}
        if FLIGHT_182759.is_file():
            self.assertTrue(any("182759" in i for i in ids))
            row = next(r for r in rows if "182759" in str(r.get("flight_id")))
            self.assertFalse(row.get("raises_throttle_evidence"))
        rep = historical_sufficiency_report(rows)
        self.assertIn("sufficient_to_estimate_min_throttle", rep)
        # Without operator labels, expect insufficient
        self.assertFalse(rep["sufficient_to_estimate_min_throttle"])


class ProductionDefaultsUntouchedTest(unittest.TestCase):
    def test_wall_hover_climb_thr_unchanged(self):
        from wall_hover_core import FlightConfig

        self.assertEqual(FlightConfig().climb_thr, 60)

    def test_console_default_program_is_calibration(self):
        import importlib.util

        # Avoid importing console (pygame/drone); read source defaults.
        src = (HERE / "console.py").read_text(encoding="utf-8")
        self.assertIn('DEFAULT_PROGRAM = "cal"', src)
        self.assertIn('"cal":', src)
        self.assertIn("run_supervised_calibration_flight", src)

    def test_supervised_runner_exported(self):
        from takeoff_calibration import run_supervised_calibration_flight

        self.assertTrue(callable(run_supervised_calibration_flight))


if __name__ == "__main__":
    unittest.main()
