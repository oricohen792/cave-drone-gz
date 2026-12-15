# Probation + camera integration offline replay

Flight: `real/ufo/results/20261215/20261215-132330-wallhover`  
Baseline: `bb839668` vs current working tree.  
Input: timestamped JPEG frames (not MP4). Virtual capture timestamps; `offline_ignore_match_budget=True`.

## Confirmed root causes

1. **History bypassed probation**  
   In `bb839668`, a successful origin-linked history match called `_set_primary_proven(..., reason=proactive_rekey_frame_N)` without requiring `ReferenceStatus.PROVEN` or a validation streak. Linked-to-origin was treated as proven. Live CSV: max `candidate_validation_streak=0`, yet primaries jumped 60→62→64→65→67→69→70→71; frame 69 was rejected for `candidate_blur` then promoted by frame 70.

2. **Decoder camera path unused at runtime**  
   Recording: empty `camera_interframe_ms` / `camera_read_duration_ms`, `camera_publish_age_ms=0`, `vision_input_age_ms=0` — matches legacy fallthrough in `wall_hover_runtime.py`. Causes: (a) silent `except` around `take_if_newer` then legacy `video.frame`; (b) long-lived console `Video` predating decoder snapshot API while companions loaded from the selected commit. Ping/UDP empties are a related long-lived-driver observability issue; ping monitor is now re-asserted pre-flight (no extra network traffic).

## Comparison (algorithmic)

| Metric | Before (bb839668) | After (fix) |
| --- | --- | --- |
| total_input_frames | 83 | 83 |
| absolute_measurements | 71 | 71 |
| relative_measurements | 9 | 8 |
| local_acquisitions | 0 | 0 |
| unknown_measurements | 2 | 3 |
| tracking_loss_episodes | 1 | 1 |
| longest_tracking_loss_s | 0.88 | 0.88 |
| last_successful_absolute_t | 4.05 | 4.05 |
| candidates_nominated | 2 | 0 |
| candidates_promoted | 0 | 0 |
| candidates_rejected | 0 | 0 |
| max_candidate_validation_streak | 0 | 0 |
| primary_reference_changes | 9 | 1 |
| historical_promotions_blocked | 0 | 11 |
| backup_recoveries | 0 | 0 |
| proc_ms_median / p95 / max | 6.5 / 18.5 / 21.6 | 4.8 / 19.3 / 28.0 |
| deadline_violations_80ms (wall proc) | 0 | 0 |

Tracking absolute count and last absolute time are unchanged vs baseline on this JPEG replay. Primary churn collapses (9→1). This does **not** extend absolute tracking past the original ~4.05 s (landing decision was ~5.05 s in the live flight).

## Frames 62 / 64 / 69

| Frame | Before | After |
| --- | --- | --- |
| 62 | Candidate nominated; next frame promotes via `proactive_rekey_frame_62` | History measure-only; primary stays origin (1); promotion blocked |
| 64 | Same pattern → `proactive_rekey_frame_64` | Primary stays 1; blocked |
| 69 | Live flight: blur reject then `proactive_rekey_frame_69` by 70. Offline JPEG: promoted via history without live blur path | Never primary; blocked as unvalidated/rejected path |

Detail CSV: `20261215-132330-frames-60-83.csv`.

## Regression 20261215-124430 (frames 57–68)

Primary changes 11→1; historical promotions blocked 0→15. After fix, frame 62 does **not** replace an earlier primary through history; primary remains origin (1).

## Camera interface tests

`test_camera_decoder_interface.py`: decoder timestamps preserved; 50/100 ms schedules; no duplicate consume; no silent legacy on None/exception; console legacy Video upgraded pre-flight.

## Caveat

Successful offline replay does **not** prove the physical drone would have flown differently. Metrics are algorithmic observations on recorded JPEGs only.
