# Replay 20261215-145425 — Y-lock cached + absolute budget

- Baseline `262375aa` vs current
- Frames: 134
- stop_climb_enter_t (aligned to flight elapsed@174): 3.4819999999999998
- Control-period ticks inserted between frames (capture timestamps).
- Vision: `offline_ignore_match_budget=True` (capture-time replay).

## Summary

| Metric | Baseline | Current |
| --- | --- | --- |
| y_lock_t | None | 4.49 |
| y_lock_reason |  | stop_climb_timeout_cached |
| y_lock_source |  | cached |
| land_t | 5.47 | 5.47 |
| land_reason | no usable absolute measurement for 1.0s (camera_age=0.04s) | no usable absolute measurement for 1.0s (camera_age=0.04s) |
| last_absolute_t | 4.47 | 4.47 |
| abs_after_174 | 0 | 0 |
| abs_attempted_after_174 | 0 | 28 |
| abs_budget_skip_after_174 | 0 | 0 |
| local_frames | 0 | 0 |
| proc mean/p95/max ms | {'n': 134, 'mean_ms': 9.98, 'p50_ms': 5.29, 'p95_ms': 28.19, 'max_ms': 33.26} | {'n': 134, 'mean_ms': 13.26, 'p50_ms': 8.29, 'p95_ms': 32.95, 'max_ms': 41.72} |

## Answers

- **y_would_lock_at_451**: True
- **y_lock_source**: cached
- **additional_absolute_after_174**: 0
- **abs_attempted_after_174_current**: 28
- **abs_attempted_after_174_baseline**: 0
- **abs_budget_skip_after_174_current**: 0
- **abs_budget_skip_after_174_baseline**: 0
- **local_recovery**: False
- **landing_changed**: False
- **current_land_t**: 5.47
- **baseline_land_t**: 5.47

## Drift findings (from flight CSV + ORB on JPEGs)

- ORB 167→174 median dx≈23px; CSV X 69.9→100.5 — measured lateral motion is consistent with the images (not a pure coordinate glitch).
- Roll saturated at takeoff_roll_limit=35 after close_extra released; while close_extra>0, close_roll_limit=12 capped lateral authority.
- Requested vs transmitted roll matched after ~1 control period of lag when limit jumped 12→35 (frames 166–167).
- Persistent `large_image_rotation_may_mimic_translation` / `rotation_ambiguous_translation` blocked normal calm Y-lock; timeout path is what should have locked at ~4.51s.
- Tuning hypothesis (not changed): post-liftoff lateral authority while `ignore_y` + close_roll_limit may be insufficient for this climb geometry.

Offline replay does **not** prove the physical flight would have succeeded.

## Notes

- Y-lock at t=4.49 used **cached** absolute from frame 174 (age≈20ms); baseline did not lock.
- Absolute matching after 174: attempted on current (28 frames) with `absolute_matching_failed` on most; **0** successful absolute recoveries. Baseline lacked `absolute_matching_attempted` diag (shows 0); flight had wrongly set `absolute_skipped_due_to_budget` when only wide was skipped — fixed in unit test + vision scheduling.
- LOCAL recovery: none in offline replay.
- Landing unchanged at t=5.47 (absolute watchdog); Y-lock alone does not extend absolute health.
