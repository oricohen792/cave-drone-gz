"""LOCAL reference loss / reacquisition lifecycle (no drone)."""
from __future__ import annotations

import os
import sys
import time
import unittest

import cv2
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)

MATCHER = os.path.join(HERE, "wall_flow_v3.py")

from wall_hover_vision import (
    LOCAL_LOST_TIMEOUT_MS,
    LOCAL_MAX_CONSECUTIVE_FAILURES,
    LOCAL_MAX_RESETS,
    LOCAL_MIN_RESET_INTERVAL_S,
    LocalCandidate,
    LocalTrackingState,
    ReferenceTracker,
)


def _bgr(seed=0):
    rng = np.random.RandomState(seed)
    g = rng.randint(30, 220, (180, 240), dtype=np.uint8)
    for i in range(10):
        cv2.rectangle(g, (5 + i * 20, 5), (18 + i * 20, 60), int(180 - i * 5), -1)
    return cv2.cvtColor(g, cv2.COLOR_GRAY2BGR)


class LocalReacquisitionTests(unittest.TestCase):
    def setUp(self):
        self.tr = ReferenceTracker(MATCHER, offline_ignore_match_budget=True)
        ok, _, _ = self.tr.lock_origin(_bgr(1), 0.0)
        self.assertTrue(ok)
        gray = cv2.cvtColor(_bgr(50), cv2.COLOR_BGR2GRAY)
        self.tr.local_active = True
        self.tr.local_ref_gray = gray
        self.tr.local_ref_id = 50
        self.tr.local_ref_t = 1.0
        self.tr.local_ref_score = 1.0
        self.tr.local_reset_count = 1
        self.tr.local_last_reset_t = 0.0  # cooldown expired
        self.tr.local_tracking_state = LocalTrackingState.LOCAL_TRACKING.value
        self.tr.local_acquisition_state = "TRACKING_LOCAL"
        self.tr.local_last_success_capture_t = 1.0
        self.tr.local_last_success_fid = 50
        self.tr.last_absolute_capture_t = 0.5

    def test_one_transient_failure_preserves_local(self):
        lost = self.tr._note_local_match_failure(51, 1.05, "insufficient_inliers")
        self.assertFalse(lost)
        self.assertTrue(self.tr.local_active)
        self.assertEqual(self.tr.local_consecutive_failures, 1)
        self.assertEqual(self.tr.local_tracking_state, LocalTrackingState.LOCAL_DEGRADED.value)

    def test_three_consecutive_failures_initiate_reacquisition(self):
        self.assertFalse(self.tr._note_local_match_failure(51, 1.05, "fail"))
        self.assertFalse(self.tr._note_local_match_failure(52, 1.09, "fail"))
        lost = self.tr._note_local_match_failure(53, 1.13, "fail")
        self.assertTrue(lost)
        self.assertFalse(self.tr.local_active)
        self.assertTrue(self.tr.local_reacquisition_started)
        self.assertTrue(self.tr.force_immediate_local)
        self.assertEqual(self.tr.local_previous_reference_id, 50)
        self.assertIn(50, self.tr.local_failed_candidate_set)
        self.assertEqual(self.tr.local_tracking_state, LocalTrackingState.LOCAL_REACQUIRING.value)
        self.assertEqual(LOCAL_MAX_CONSECUTIVE_FAILURES, 3)

    def test_success_resets_failure_counter(self):
        self.tr._note_local_match_failure(51, 1.05, "fail")
        self.tr._note_local_match_failure(52, 1.09, "fail")
        self.tr._note_local_match_success(53, 1.13)
        self.assertEqual(self.tr.local_consecutive_failures, 0)
        self.assertEqual(self.tr.local_tracking_state, LocalTrackingState.LOCAL_TRACKING.value)

    def test_duplicate_frames_do_not_advance_failures(self):
        self.tr._note_local_match_failure(51, 1.05, "fail")
        self.tr._note_local_match_failure(51, 1.05, "fail")
        self.tr._note_local_match_failure(51, 1.06, "fail")
        self.assertEqual(self.tr.local_consecutive_failures, 1)
        self.assertTrue(self.tr.local_active)

    def test_budget_skips_do_not_count(self):
        lost = self.tr._note_local_match_failure(51, 1.05, "fail", budget_skipped=True)
        self.assertFalse(lost)
        self.assertEqual(self.tr.local_consecutive_failures, 0)
        self.assertTrue(self.tr.local_active)

    def test_timeout_loss_without_three_failures(self):
        self.tr.local_last_success_capture_t = 1.0
        t = 1.0 + (LOCAL_LOST_TIMEOUT_MS + 10.0) / 1000.0
        lost = self.tr._note_local_match_failure(60, t, "fail")
        self.assertTrue(lost)
        self.assertFalse(self.tr.local_active)

    def test_replacement_search_without_absolute_recovery(self):
        self.tr._declare_local_lost(70, 2.0, reason="unit_test_lost")
        self.assertFalse(self.tr.local_active)
        self.assertTrue(self.tr.force_immediate_local)
        seeking = (not self.tr.local_active) and (
            self.tr.force_immediate_local or self.tr.local_reacquisition_started
        )
        self.assertTrue(seeking)

    def test_failed_reference_excluded_from_reselection(self):
        self.tr._declare_local_lost(71, 2.0, reason="unit")
        self.assertIn(50, self.tr.local_failed_candidate_set)
        cand = LocalCandidate(
            frame_id=50,
            capture_t=2.1,
            gray=cv2.cvtColor(_bgr(50), cv2.COLOR_BGR2GRAY),
            sharpness=100.0,
            feature_count=40,
            score=2.0,
        )
        self.tr.local_candidates.append(cand)
        best, *_rest = self.tr._best_local_candidate(exclude_id=99, now_capture_t=2.2)
        if best is not None:
            self.assertNotEqual(best.frame_id, 50)

    def test_reset_limits_still_block_activation(self):
        self.tr.local_reset_count = 1
        self.tr.local_last_reset_t = time.monotonic()
        self.tr._declare_local_lost(79, 2.9, reason="unit_pre_accept")
        ok, reason = self.tr._local_activation_allowed()
        self.assertFalse(ok)
        self.assertEqual(reason, "minimum_reset_interval")
        cand = LocalCandidate(
            frame_id=80,
            capture_t=3.0,
            gray=cv2.cvtColor(_bgr(80), cv2.COLOR_BGR2GRAY),
            sharpness=200.0,
            feature_count=50,
            score=2.0,
        )
        accepted = self.tr._accept_local_reference(cand, _bgr(80), cand.gray)
        self.assertFalse(accepted)
        self.assertEqual(self.tr.local_replacement_block_reason, "minimum_reset_interval")
        self.assertFalse(self.tr.local_active)

    def test_absolute_watchdog_unchanged_by_local_loss(self):
        self.tr.last_absolute_capture_t = time.monotonic() - 0.4
        before = self.tr._absolute_watchdog_remaining_ms()
        self.tr._declare_local_lost(90, 4.0, reason="unit")
        after = self.tr._absolute_watchdog_remaining_ms()
        self.assertIsNotNone(before)
        self.assertIsNotNone(after)
        # Loss must not refresh absolute time (remaining should not increase).
        self.assertLessEqual(after, before + 5.0)

    def test_absolute_recovery_cancels_reacquisition(self):
        self.tr._declare_local_lost(91, 5.0, reason="unit")
        self.assertTrue(self.tr.local_reacquisition_started)
        self.tr._clear_local_reference(reason="absolute_recovered", sticky_rejection=False)
        self.assertFalse(self.tr.local_reacquisition_started)
        self.assertEqual(self.tr.local_tracking_state, LocalTrackingState.INACTIVE.value)
        self.assertFalse(self.tr.force_immediate_local)

    def test_no_infinite_reset_loop(self):
        self.tr.local_reset_count = LOCAL_MAX_RESETS
        self.tr.local_last_reset_t = 0.0
        ok, reason = self.tr._local_activation_allowed()
        self.assertFalse(ok)
        self.assertEqual(reason, "maximum_resets_reached")
        cand = LocalCandidate(
            frame_id=100,
            capture_t=6.0,
            gray=cv2.cvtColor(_bgr(100), cv2.COLOR_BGR2GRAY),
            sharpness=200.0,
            feature_count=50,
            score=2.0,
        )
        self.assertFalse(self.tr._accept_local_reference(cand, _bgr(100), cand.gray))

    def test_config_contradiction_documented(self):
        # LOCAL_MIN_RESET_INTERVAL_S (1.5) > absolute watchdog (1.0).
        self.assertGreater(LOCAL_MIN_RESET_INTERVAL_S, 1.0)

    def test_process_frame_local_fail_then_reacquire_flag(self):
        def _match_fail(*_a, **_k):
            return None, 1

        self.tr._match_local_ref = _match_fail  # type: ignore
        self.tr._relocalize = lambda *_a, **_k: (  # type: ignore
            None,
            "none",
            False,
            0,
            self.tr.current_ref_id,
            __import__("wall_hover_vision", fromlist=["SimilarityPose"]).SimilarityPose(),
        )
        self.tr._try_match = lambda *_a, **_k: (None, 0)  # type: ignore
        t = 2.0
        m = None
        for i, fid in enumerate([201, 202, 203]):
            self.tr._camera_id_hint = fid
            snap = self.tr.process_frame(_bgr(fid), t + i * 0.04, camera_frame_id=fid)
            m = snap.measurement
        self.assertFalse(self.tr.local_active)
        self.assertTrue(self.tr.local_reacquisition_started)
        self.assertNotEqual(m.local_tracking_state, LocalTrackingState.LOCAL_TRACKING.value)

    def test_search_allowed_during_activation_cooldown(self):
        """Search/validate may proceed while activation is blocked by reset interval."""
        self.tr.local_last_reset_t = time.monotonic()
        self.tr._declare_local_lost(110, 7.0, reason="unit")
        self.assertTrue(self.tr.force_immediate_local)
        ok, reason = self.tr._local_activation_allowed()
        self.assertFalse(ok)
        self.assertEqual(reason, "minimum_reset_interval")
        # Seeking eligibility independent of activation permission.
        seeking = (not self.tr.local_active) and self.tr.force_immediate_local
        self.assertTrue(seeking)


if __name__ == "__main__":
    unittest.main()
