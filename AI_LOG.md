# AI_LOG.md

## Difficult points

The problems that caused the most trouble during the project. For each: what
went wrong, why, and how it was solved.

| # | Task | Difficult point | Cause | Solution |
|---|---|---|---|---|
| 1 | T1 | Lighting test cases showed no difference between thresholds | The artificial lighting was too mild | Stronger gradient, vignette and hard-shadow cases; Otsu then fell to 52% and 61% |
| 2 | T1 | Background normalisation destroyed thin letters | A box-filter estimate of the background swallowed the strokes | Gaussian background estimate + CLAHE + adaptive threshold |
| 3 | T2 | The whole paper was chosen instead of the grid | The paper edge is also a quadrilateral and is larger | Each candidate scored by lattice regularity (letters on cell centres), not by area |
| 4 | T2 | Grid frame missed when a letter touches it | The contour is no longer a clean quadrilateral | Convex hull of each contour before simplifying |
| 5 | T2 | Cells offset by ~5 px at the corners | The outer edge of the printed border was taken in some frames, the inner edge in others | `snap_to_inner_edge` moves the corners to the inner edge, where the cells start |
| 6 | T3 | P, C, S, J read as `I` on photos | A non-flat page shifts letters by a third of a cell, and a strict crop cut them | Cell window 0.3 cell larger + the component nearest the cell centre |
| 7 | T3 | Similar letters confused (O/Q, O/D, I/L, U/V, C/G) | Template scores within a few hundredths | Hole count + one shape feature per pair, used only when the top two are close |
| 8 | T3 | Grid read upside down | N, S, Z, H, O, X look the same rotated, so confidence cannot decide | Read at 0/90/180/270° and keep the reading that finds the most words |
| 9 | T3 | Tolerant search "found" words not in the grid (`ROBOT`) | Any cell could be changed | Changes allowed only in low-confidence cells whose top-3 contains the letter |
| 10 | T4 | Overlay drifted ~20 px over time | Frame-to-frame homographies were chained and their errors added up | Pose computed from the key frame directly (drift 0.3 px) |
| 11 | T4 | Blurred frames missed or good frames rejected | One fixed blur threshold for every camera and distance | Sharpness measured on the page and compared with its own recent peak |
| 12 | T4 | Overlay stayed on an empty table / did not come back after re-lock | Blur counter not reset when the pose was dropped | Hide after 2 blurred frames, drop after 8, reset counters on drop |
| 13 | T4 | Paper swap not detected | 8×8 cell signature could not tell different letters apart (0.66 correlation) | 16×16 signature, 0.9 threshold, immediate check when points vanish |
| 14 | T4 | A shadow inverted the page (black ↔ white) | Ink polarity decided by a global Otsu split | Local test: each pixel compared with its surroundings |
| 15 | T5 | Word lines drawn over the hand | No occlusion handling | Local NCC against the grid stored at reading time; a shadow does not trigger it |
| 16 | T5 | A hand moved the corners by ~4 px | Re-anchoring on a detection disturbed by the hand | Re-anchor only when the detection agrees within 1.5% of the diagonal |
| 17 | T5 | Overlay trailed a moving page | Fixed smoothing gain | Gain grows with the distance between tracked and displayed corners |
| 18 | T5 | Speed fell from 43 to 29.6 FPS | The whole frame was warped for the overlay (11.5 ms) | Warp only the grid's bounding box (≈6 ms); 34.5 FPS |
| 19 | Integration | Processing a video file never finished | The video looped forever by default | Stop at the last frame; `--loop` to replay |
| 20 | T3 | Fonts with serifs read poorly (Georgia 70%, Courier 61%) | The Hershey templates are thin and have no serifs | 21 printed fonts (sans, serif, mono; regular and bold) drawn once by `tools/make_font_templates.py` into `t3/font_templates.npz`, loaded with NumPy only. Words found: Georgia photo 1/8 → 7/8, Courier 1/8 → 7/8, Georgia video 0/8 → 7/8 (with re-reads every 10 frames, now the default) |
| 21 | T5 | Lines disappeared with no hand on the page (up to 64% of cells hidden) | Pixel NCC at 16 px per cell breaks under blur and a few pixels of misalignment | Per-cell test: saturation rises, or ink contrast (std/mean, so shading cancels) and the coarse 4×4 shape are both gone; neighbours added on weaker evidence; a cell is released after 2 clear frames; mask kept on blurred frames. False cells 0.2%, covered cells found 100% |
| 22 | T4 | Pose lost under a hand or after a short blurry pan, and every line vanished until the page was read again | Tracked points were never replaced, and tracking paused on blurred frames, leaving one large jump | Points re-seeded from the visible paper (never under the hand) when fewer than 75% remain; optical flow kept running through blur, but a blurred step is kept only while ≥ 60% of points agree (heavy synthetic blur otherwise drifted the points and raised full detection from 3% to 19%; now 6.7%). Drops on the test video: 8 → 2 |
| 23 | T4 | After a lost pose the same page was read again, and with a hand on it the new read was wrong | The page was forgotten on LOST | The page is remembered; when found again it is compared cell by cell and restored at once, with the grid size it had before |
| 24 | T4 | Paper swap reported for a still page | The 16×16 binarised signature at 0.9 breaks under blur | 8×8 grey signature with the shape every cell shares removed (same page ≥ 0.60 of cells match, another ≤ 0.28); a swap must be seen on 3 checks in a row, lines hidden meanwhile; covered cells ignored |

**Total: 24 difficult points** — all solved.
