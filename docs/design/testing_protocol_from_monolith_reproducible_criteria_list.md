# Reproducible Criteria List

This is the direct list to use in rebuttal text. It intentionally keeps WP and
the two relevant JTA population choices: without the paper scene filter
(`61` test scenes) and with `h2p5_p75` (`22` test scenes). JTA_Ext is omitted
from this compact table. A `0` means the criterion does not exist for that
dataset. Direct person-frame ratios use annotated `(person, frame)` cells as
denominator. Short is listed last because it is derived after all frame-level
cuts.

| criterion | exact reproducible rule | WP test ratio | JTA test ratio, no `h2p5_p75` | JTA test ratio, with `h2p5_p75` |
|---|---|---:|---:|---:|
| GT-offset / annotation bias | High-confidence RTMLib keypoints (`conf >= 5.0`) vs GT 2D, selected limb joints, offset normalized by bbox diagonal, significant magnitude `> 0.0262`, directionally consistent WP segment detector, suspicious segment length `>= 120` frames. Whole raw seq is dropped when a suspicious range overlaps it. | 116 / 360 raw seq (32.22%) | 354 / 2950 raw seq (12.00%) | 170 / 951 raw seq (17.88%) |
| Raw visibility | Raw dataset visibility flag only: `bundle.kp2d[..., 2] == 0.0` on native JTA-22 joints. For direct person-frame reporting, collapse by `mean_22(raw_vis_bad) > 0.50`; in the final full producer it is OR-ed per joint with other BAD signals. | 0 | 317073 / 1433757 person-frames (22.11%) | 73412 / 496747 person-frames (14.78%) |
| Out-of-image | A joint is OOI when projected/labelled `(x, y)` is outside image bounds. Person-frame BAD uses a strict `mean_j(is_ooi) > 0.50` threshold, so for 22-joint JTA this means at least 12 joints; for SMPL-24 WP this means at least 13 joints. | OOI-only policy: 52 / 360 no-kept seq (14.44%); kept frames 249734 / 253808 (98.39%) | Direct OOI: 52405 / 1433757 person-frames (3.66%); OOI-only policy: 8 / 2950 no-kept seq (0.27%) | Direct OOI: 41502 / 496747 person-frames (8.35%); OOI-only policy: 6 / 951 no-kept seq (0.63%) |
| Small bbox | Online dim #6 from raw 22-joint kp2d: `bbox_h_padded = (nanmax(y) - nanmin(y)) * (1 + 2 * 0.15)`; invalid when finite and `< 50 px`; broadcast to all 22 joints. | 0 | 263646 / 1433757 person-frames (18.39%) | 72891 / 496747 person-frames (14.67%) |
| Extreme camera | Dim #1 invalid mask: closest-joint camera-space depth `min_depth_m < 2.5`. This is per `(person, frame)`, not scene-level; the invalid bit is broadcast to all 22 joints. | 0 | 5905 / 1433757 person-frames (0.41%) | 385 / 496747 person-frames (0.08%) |
| Single-ground polygon / ground validity | Dim #5a: any on-screen ankle inside the manual exclude polygon. Dim #5b: manually inspected step / ground-height consistency; the lowest joint height relative to the given ground plane must stay in `[-0.1, 0.3]` m, implemented as category neither keep (`0`) nor NaN sentinel (`255`). Report the union `dim5a OR dim5b`; both are one single-ground protocol branch. | 0 | Union: 238300 / 1433757 person-frames (16.62%); components polygon 14.16%, ground 8.69%, overlap 6.23% | Union: 95574 / 496747 person-frames (19.24%); components polygon 13.54%, ground 12.37%, overlap 6.67% |
| Short subsegment | **Last step.** After all BAD-frame cuts, contiguous kept runs shorter than `N_FRAME_MIN_SEQ = 120` frames are dropped. This is `< 120`, not `<= 120`; it is not an independent raw signal. | Full-policy no-kept after non-bias cuts: 52 / 360 raw seq (14.44%) | Full-policy no-kept after non-bias cuts: 682 / 2950 raw seq (23.12%) | Full-policy no-kept after non-bias cuts: 101 / 951 raw seq (10.62%) |

The final `full` policy then applies the unified temporal rule to the OR-ed
per-joint BAD mask: BAD frame when `mean_j(bad_seq[t, j]) > 0.50`; kill BAD
runs of length `>= 20`; kill any 120-frame window with more than 60 BAD frames;
drop kept runs shorter than 120 frames.

Concrete GT-offset definition used by the final WP/JTA-port bias detector:

- Compare selected limb joints against RTMLib keypoints with high confidence
  (`conf >= 5.0`).
- Normalize offsets by bbox diagonal.
- Significant per-frame magnitude threshold: `0.0262`, calibrated from manual
  sampled labels (`A_P90` in the original WP calibration).
- Directional consistency: WP `Compare_Aggregated_V1` with a 45 degree cone
  and log-symmetric relative magnitude threshold `0.5`.
- Segment persistence: suspicious segment length `>= 120` frames. This is
  about 2.4 s for WorldPose at 50 FPS and 4.0 s for JTA at 30 FPS.
