# Replay 20261215-142507 — LOCAL / Y-lock A/B

- Recording commit: `062d1f99`
- Baseline code: `0e11a4b7`
- Current code: working tree at replay time
- Frames: **149** JPEG captures (diag images excluded)
- Clock: capture timestamps for aging/cooldown/watchdog/Y-lock; `offline_ignore_match_budget=True` (host speed ≠ live budget skips). `wall_proc_ms` is measured offline host time only.

## Original flight (from recorded CSV/JSON)

- Last absolute ≈ frame 185 / t=4.87–4.91s
- LOCAL 189 activated ≈ t=5.14s with `local_last_success_age_ms≈105.8` (candidate age, pre-fix)
- LOCAL lost by t=5.26s (`age≈218ms`)
- Replacement blocked by `minimum_reset_interval` at t=5.42s
- LAND at **t=5.866s**: no usable absolute for 1.0s
- Y unlocked throughout recorded CSV (ends t=5.84; land on control tick)

## Baseline fidelity / discrepancies

Baseline offline **does** reproduce the hard failure class: automatic LAND from `TRACK_LOST_LAND_S=1.0s` with no absolute recovery. Significant path differences vs live:

| Item | Live recording | Offline baseline/current |
| --- | --- | --- |
| last absolute | frame 185 / ~4.87s | frame 170 / t=4.32 |
| first LOCAL | id 189 @ ~5.14s | id 180 @ 4.79 |
| LOCAL lost | ~5.26s (age≈218ms) | t=4.89 (genuine coverage fail on ref 180) |
| LAND | 5.866s | 5.4 |
| Y-lock | never | never |

Cause: offline replays every saved JPEG with full matching (`offline_ignore_match_budget=True`), while live skipped some matches under the processing budget and retained absolute longer. Missing JPEG gaps (193/194/196/…) also differ from the live camera stream. Conclusions below separate **verified tracking deltas** from **hypothetical flight response**.

## Summary table

| Metric | Baseline 0e11a4b7 | Current |
| --- | --- | --- |
| first_local_t | 4.79 | 4.79 |
| first_local_id | 180 | 180 |
| local_lost_t | 4.89 | 4.89 |
| y_lock_t | None | None |
| y_lock_reason |  |  |
| y_lock_target | None | None |
| land_t | 5.4 | 5.4 |
| land_reason | no usable absolute measurement for 1.0s (camera_age=0.00s) | no usable absolute measurement for 1.0s (camera_age=0.00s) |
| abs_recover_after_loss | False | False |
| last_absolute_t | 4.32 | 4.32 |
| LOCAL activation age_ms | 99.99999999999964 | 0.0 |
| LOCAL activation (x,y,s) | (0.0, 0.0, 1.0) | (-0.48932930406533615, -10.975449544082238, 0.9907758162063565) |

## Focus frames 180–210 — Current

| frame_id | capture_t | pose_mode | absolute | local_ref_id | local_last_success_age_ms | local_consecutive_failures | local_validation_streak | local_replacement_block_reason | inlier_count | spatial_coverage | x | y | s | alt_locked | y_lock_reason | absolute_watchdog_remaining_ms | wall_proc_ms |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 180 | 4.690 | RELATIVE | 0 | -1 |  | 0 | 1 |  | 27 | 0.086 | 0.034 | -9.860 | 1.000 | 0 |  | 630.000 | 35.440 |
| 181 | 4.710 | RELATIVE | 0 | -1 |  | 0 | 1 |  | 31 | 0.131 | -0.353 | -5.193 | 0.996 | 0 |  | 610.000 | 36.590 |
| 182 | 4.750 | RELATIVE | 0 | -1 |  | 0 | 2 |  | 33 | 0.139 | -0.241 | -3.711 | 0.997 | 0 |  | 570.000 | 35.080 |
| 183 | 4.790 | LOCAL | 0 | 180 | 0.000 | 0 | 3 |  | 31 | 0.131 | -0.489 | -10.975 | 0.991 | 0 |  | 530.000 | 6.260 |
| 184 | 4.830 | LOCAL | 0 | 180 | 0.000 | 0 | 3 |  | 31 | 0.131 | -0.271 | -11.003 | 0.990 | 0 |  | 490.000 | 9.900 |
| 185 | 4.850 | LOCAL | 0 | 180 | 0.000 | 0 | 3 |  | 31 | 0.131 | -0.155 | -2.714 | 0.989 | 0 |  | 470.000 | 5.740 |
| 186 | 4.890 | RELATIVE | 0 | 180 | 40.000 | 1 | 3 |  | 19 | 0.046 | 0.270 | 16.248 | 1.002 | 0 |  | 430.000 | 34.890 |
| 187 | 4.930 | RELATIVE | 0 | 180 | 80.000 | 2 | 3 |  | 26 | 0.214 | 0.572 | 13.382 | 0.999 | 0 |  | 390.000 | 34.760 |
| 188 | 4.970 | RELATIVE | 0 | -1 | 120.000 | 0 | 1 | minimum_reset_interval | 28 | 0.112 | 0.546 | 5.459 | 1.001 | 0 |  | 350.000 | 36.990 |
| 189 | 5.010 | RELATIVE | 0 | -1 | 160.000 | 0 | 1 | minimum_reset_interval | 32 | 0.348 | 0.602 | -1.512 | 0.997 | 0 |  | 310.000 | 36.970 |
| 190 | 5.040 | RELATIVE | 0 | -1 | 190.000 | 0 | 2 | minimum_reset_interval | 30 | 0.154 | 0.655 | 0.333 | 0.999 | 0 |  | 280.000 | 34.800 |
| 191 | 5.080 | RELATIVE | 0 | -1 | 230.000 | 0 | 3 | minimum_reset_interval | 29 | 0.339 | 0.940 | -1.787 | 0.994 | 0 |  | 240.000 | 34.840 |
| 192 | 5.120 | RELATIVE | 0 | -1 | 270.000 | 0 | 1 | minimum_reset_interval | 31 | 0.258 | 0.873 | -8.042 | 0.993 | 0 |  | 200.000 | 37.010 |
| 195 | 5.220 | RELATIVE | 0 | -1 | 370.000 | 0 | 1 | minimum_reset_interval | 25 | 0.226 | 1.252 | -11.459 | 0.995 | 0 |  | 100.000 | 37.290 |
| 197 | 5.300 | RELATIVE | 0 | -1 | 450.000 | 0 | 1 | minimum_reset_interval | 39 | 0.343 | 1.102 | 0.088 | 0.997 | 0 |  | 20.000 | 33.130 |
| 200 | 5.400 | RELATIVE | 0 | -1 | 550.000 | 0 | 2 | minimum_reset_interval | 33 | 0.310 | 2.436 | 0.239 | 0.994 | 0 |  | 0.000 | 28.580 |
| 203 | 5.510 | RELATIVE | 0 | -1 | 660.000 | 0 | 3 | minimum_reset_interval | 33 | 0.322 | 2.563 | 0.137 | 0.999 | 0 |  | 0.000 | 29.310 |
| 205 | 5.590 | RELATIVE | 0 | -1 | 740.000 | 0 | 4 | minimum_reset_interval | 39 | 0.363 | 1.569 | 1.873 | 0.999 | 0 |  | 0.000 | 29.210 |
| 208 | 5.700 | RELATIVE | 0 | -1 | 850.000 | 0 | 5 | minimum_reset_interval | 31 | 0.318 | 3.378 | 2.869 | 1.001 | 0 |  | 0.000 | 28.850 |
| 210 | 5.800 | RELATIVE | 0 | -1 | 950.000 | 0 | 1 | minimum_reset_interval | 37 | 0.345 | 2.095 | 2.140 | 1.002 | 0 |  | 0.000 | 28.100 |

## Focus frames 180–210 — Baseline

| frame_id | capture_t | pose_mode | absolute | local_ref_id | local_last_success_age_ms | local_consecutive_failures | local_validation_streak | local_replacement_block_reason | inlier_count | spatial_coverage | x | y | s | alt_locked | y_lock_reason | absolute_watchdog_remaining_ms | wall_proc_ms |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 180 | 4.690 | RELATIVE | 0 | -1 |  | 0 | 1 |  | 27 | 0.086 | 0.034 | -9.860 | 1.000 | 0 |  | 630.000 | 28.080 |
| 181 | 4.710 | RELATIVE | 0 | -1 |  | 0 | 1 |  | 31 | 0.131 | -0.353 | -5.193 | 0.996 | 0 |  | 610.000 | 30.030 |
| 182 | 4.750 | RELATIVE | 0 | -1 |  | 0 | 2 |  | 33 | 0.139 | -0.241 | -3.711 | 0.997 | 0 |  | 570.000 | 28.390 |
| 183 | 4.790 | LOCAL | 0 | 180 | 100.000 | 0 | 3 |  | 31 | 0.131 | 0.000 | 0.000 | 1.000 | 0 |  | 530.000 | 3.470 |
| 184 | 4.830 | LOCAL | 0 | 180 | 0.000 | 0 | 3 |  | 31 | 0.131 | -0.271 | -11.003 | 0.990 | 0 |  | 490.000 | 6.140 |
| 185 | 4.850 | LOCAL | 0 | 180 | 0.000 | 0 | 3 |  | 31 | 0.131 | -0.155 | -2.714 | 0.989 | 0 |  | 470.000 | 3.270 |
| 186 | 4.890 | RELATIVE | 0 | 180 | 40.000 | 1 | 3 |  | 19 | 0.046 | 0.270 | 16.248 | 1.002 | 0 |  | 430.000 | 28.130 |
| 187 | 4.930 | RELATIVE | 0 | 180 | 80.000 | 2 | 3 |  | 26 | 0.214 | 0.572 | 13.382 | 0.999 | 0 |  | 390.000 | 28.370 |
| 188 | 4.970 | RELATIVE | 0 | -1 | 120.000 | 0 | 1 | minimum_reset_interval | 28 | 0.112 | 0.546 | 5.459 | 1.001 | 0 |  | 350.000 | 29.770 |
| 189 | 5.010 | RELATIVE | 0 | -1 | 160.000 | 0 | 1 | minimum_reset_interval | 32 | 0.348 | 0.602 | -1.512 | 0.997 | 0 |  | 310.000 | 29.480 |
| 190 | 5.040 | RELATIVE | 0 | -1 | 190.000 | 0 | 2 | minimum_reset_interval | 30 | 0.154 | 0.655 | 0.333 | 0.999 | 0 |  | 280.000 | 28.310 |
| 191 | 5.080 | RELATIVE | 0 | -1 | 230.000 | 0 | 3 | minimum_reset_interval | 29 | 0.339 | 0.940 | -1.787 | 0.994 | 0 |  | 240.000 | 28.180 |
| 192 | 5.120 | RELATIVE | 0 | -1 | 270.000 | 0 | 1 | minimum_reset_interval | 31 | 0.258 | 0.873 | -8.042 | 0.993 | 0 |  | 200.000 | 29.770 |
| 195 | 5.220 | RELATIVE | 0 | -1 | 370.000 | 0 | 1 | minimum_reset_interval | 25 | 0.226 | 1.252 | -11.459 | 0.995 | 0 |  | 100.000 | 29.400 |
| 197 | 5.300 | RELATIVE | 0 | -1 | 450.000 | 0 | 1 | minimum_reset_interval | 39 | 0.343 | 1.102 | 0.088 | 0.997 | 0 |  | 20.000 | 29.740 |
| 200 | 5.400 | RELATIVE | 0 | -1 | 550.000 | 0 | 2 | minimum_reset_interval | 33 | 0.310 | 2.436 | 0.239 | 0.994 | 0 |  | 0.000 | 28.240 |
| 203 | 5.510 | RELATIVE | 0 | -1 | 660.000 | 0 | 3 | minimum_reset_interval | 33 | 0.322 | 2.563 | 0.137 | 0.999 | 0 |  | 0.000 | 28.070 |
| 205 | 5.590 | RELATIVE | 0 | -1 | 740.000 | 0 | 4 | minimum_reset_interval | 39 | 0.363 | 1.569 | 1.873 | 0.999 | 0 |  | 0.000 | 28.510 |
| 208 | 5.700 | RELATIVE | 0 | -1 | 850.000 | 0 | 5 | minimum_reset_interval | 31 | 0.318 | 3.378 | 2.869 | 1.001 | 0 |  | 0.000 | 28.880 |
| 210 | 5.800 | RELATIVE | 0 | -1 | 950.000 | 0 | 1 | minimum_reset_interval | 37 | 0.345 | 2.095 | 2.140 | 1.002 | 0 |  | 0.000 | 28.250 |

## Plot

See `plot_tracking_y_watchdog.png`.

## Explicit answers

**1_bugs_fixed**

Demonstrably fixed on this recording (offline A/B):
- **Validation-time last-success init**: baseline LOCAL activation age≈99.99999999999964ms (frame 183); current age≈0.0ms (frame 183). Inflated candidate-age at activation is fixed.
- **Linked LOCAL pose at activation**: baseline activation (x,y,s)=(0.0, 0.0, 1.0); current=(-0.48932930406533615, -10.975449544082238, 0.9907758162063565) — current carries continuity from the validating match instead of resetting to identity.
- **Capture-time LOCAL reset cooldown** is active in current (same `minimum_reset_interval` block reason appears; cooldown is no longer wall-clock dependent).
- **Y-lock STOP_CLIMB fallback**: code path exists only in current; **did not activate** here (y_lock_t=None). Offline last absolute is at t=4.32s, before the 1.0s STOP_CLIMB timeout window still has absolute `NEW_VALID` samples — fallback is gated on absolute-usable measurements, so this recording’s offline trajectory cannot exercise it.
- **Budget-skip vs consecutive failure counting**: not demonstrable here because `offline_ignore_match_budget=True` disables live budget skips by design.
LOCAL 189 never activates offline (live-only id). Frame 195 current: mode=RELATIVE, local_id=-1, age=370.0000000000001. LOCAL 189 still tracking at/after 195? False.

**2_still_land**

Yes. Current replay still issues automatic LAND at t=5.400s — no usable absolute measurement for 1.0s (camera_age=0.00s). Verified tracking outcome only; offline replay cannot establish how the physical drone would have responded to different stick commands.

**3_earliest_remaining_failure**

Earliest remaining hard failure: **absolute track loss** with no absolute recovery before `TRACK_LOST_LAND_S=1.0s`. In this offline run that is compounded by (1) early loss of LOCAL 180 on genuine insufficient spatial coverage (not age inflation), and (2) `LOCAL_MIN_RESET_INTERVAL_S=1.5s` blocking replacement activation while the 1.0s absolute watchdog expires.

**4_next_limitation**

Next limitation: Y-lock STOP_CLIMB fallback is gated on absolute `NEW_VALID` (`usable_for_absolute_pd`), so it cannot arm altitude hold from a healthy LOCAL stream during an absolute outage. Separately, `LOCAL_MIN_RESET_INTERVAL_S=1.5s` > `TRACK_LOST_LAND_S=1.0s` still prevents a replacement LOCAL origin from activating inside the absolute land window — investigate allowing replacement search/activation when absolute watchdog is already counting down, and/or allowing Y-lock fallback from LOCAL.

**local_189_activated_current**

False

**local_189_survives_195_current**

False

**baseline_land_t**

5.4

**current_land_t**

5.4

**baseline_activation_age_ms**

99.99999999999964

**current_activation_age_ms**

0.0

