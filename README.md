# Real-Time AR Word Search Solver

Real-time Classical Computer Vision project (Damascus University – AI Dept).
A hand-held camera looks at a printed word-search puzzle, the pipeline finds the
grid, reads the letters, locates the hidden words and draws AR overlays on the
live frame — with **Python + OpenCV + NumPy only** (no ML, no OCR, no
pre-trained models).

```
T1 preprocess → T2 grid + homography → T3 letters + word search → T4 tracking → T5 AR overlay
```

---

## Requirements

```bash
pip install -r requirements.txt
```

- Python ≥ 3.10
- `opencv-python`, `numpy` (runtime) and `pytest` (tests only)

---

## Quick start

```bash
# integrated pipeline (the spec's command)
python -m ar_wordsearch --source 0 --words data/words.txt

# with the debug panel, mirror for a front camera
python -m ar_wordsearch --source 0 --words data/words.txt --mirror --debug

# video file / image folder / single still image
python -m ar_wordsearch --source clip.mp4 --words data/words.txt
python -m ar_wordsearch --source data/example_1.png --words data/words.txt

# headless (writes annotated frames + a JSON summary)
python -m ar_wordsearch --source data/example_1.png --words data/words.txt \
    --headless --out artifacts_t5 --json results/t5_example1.json

# earlier demos (T1+T2 view)
python -m ar_wordsearch --task t1 --source data/example_1.png
```

### Keyboard controls (live window)

| Key | Action |
|-----|--------|
| `q` / ESC | Quit |
| `Space` | Pause / resume |
| `s` | Save snapshot (`snapshots_t5/t5_XXX_orig.png` + `_ar.png`) |
| `r` | **Reset** the tracker and the reading (spec's Reset) |
| `d` | Toggle the **debug** panel (state, reprojection error, inliers, rectified grid) |
| `+` / `-` | Zoom the display |

---

## What each task does

### T1 — Video pipeline and preprocessing
`VideoSource` (camera / video / image folder / single image), live loop, FPS
counter, snapshots, downscaled frames. Gaussian / Median / Bilateral filters,
Otsu / Adaptive thresholds, PSNR comparison, artificial motion blur.

Measured experiments (`ar_wordsearch/t1_experiments.py`, ground truth in
`data/example_1_grid.txt`):

```bash
python -m ar_wordsearch.t1_experiments filters      # results/t1_filters.csv|json
python -m ar_wordsearch.t1_experiments thresholds   # results/t1_thresholds.csv|json
                                                    # + experiments/t1_threshold_lighting.png
python -m ar_wordsearch.t1_experiments snapshots --dir snapshots_real \
    --truth data/example_1_grid.txt                 # results/t1_snapshots.csv|json
```

- **Filters**: PSNR, time and *letter-reading accuracy* for every filter on
  clean / Gaussian noise / salt-and-pepper / motion blur / noise+blur.
  Median is the only filter that survives salt-and-pepper (100% vs 4–5%),
  Bilateral is best on Gaussian noise (89%), and no filter repairs motion blur
  (~90% for all), which is why T4 skips blurred frames instead.
- **Thresholds**: Otsu vs Adaptive under uniform light, a strong gradient, a
  vignette and a hard shadow. Otsu drops to 52% (gradient) and 61% (shadow)
  of letters read; Adaptive keeps 100% and 88%.
- **Snapshots**: put the real camera snapshots (key `s` in the live window) of
  the printed `example_1` puzzle in `snapshots_real/`; the script runs
  T1 → T2 → T3 on each one and reports detection, grid size and per-letter
  accuracy against the ground truth. Use `--truth` for another puzzle.

### T2 — Grid detection and perspective transform
Contour → convex quadrilateral candidates → scored grid frame, sub-pixel corner
refinement, `getPerspectiveTransform` + `warpPerspective`, homography and its
inverse, projection-profile row/column count, cell map and neighbour map,
rejection of frames without a grid.

- **Candidates** (`t2/grid_frame.py`): convex quadrilaterals from the binary
  image, Canny edges, thick black frame strokes and the letter cluster. Each
  contour is replaced by its convex hull first, so a frame broken by a touching
  letter is still found.
- **Choosing the grid, not the biggest quad** (`t2/lattice.py`): every
  candidate is warped and tested as a letter lattice. `fit` is the share of
  letters near a cell centre, `occupancy` the share of cells holding a letter.
  The real grid scores ≈1.0 on both; the paper scores far lower because of the
  title, the word list and the margins.
- **Rows × columns**: counted from the ink **projection profile** and from the
  gaps between letter centres; the count with the best lattice fit wins.
- **Corners**: ordered TL, TR, BR, BL by a clockwise angle sort (never a crossed
  quad at any rotation), refined with `cornerSubPix`, and re-fitted from the
  letter centres with a RANSAC homography when the frame corners are off.
- **Rejection**: a blank surface, noise, a text page (also in capitals) and an
  empty rectangle all return "No Grid Detected".

Checked on the bundled photos: correct grid size on 10 of 11 (the 11th has a
wooden board covering two columns), all 24 rotations from 0° to 345°, and the
12×12 grid of `example_2.jpg` instead of its paper.

### T3 — Letter recognition and word search
- **Cell → letter**: each cell is read in a window 0.3 cell larger on every side.
  Connected components separate the letter from specks, grid lines and the
  edges of neighbouring letters; the tall component nearest the expected cell
  centre is the letter, and the broken pieces level with it are joined. The
  margin matters on photos: a page that is not flat shifts letters by a third
  of a cell, and cutting the cell strictly turned P, C, S and J into `I`.
- **Template matching** against a rendered A–Z bank (5 Hershey faces × 2
  weights, plus 21 printed TrueType fonts: sans, serif and monospace, regular
  and bold), vectorised NCC, **top-3 candidates + confidence** per cell.
  Hershey faces alone are thin and have no serifs, so Georgia and Courier pages
  were read poorly (1/8 words each). The printed fonts are drawn **once** by
  `tools/make_font_templates.py` (needs Pillow, a development tool only) into
  `ar_wordsearch/t3/font_templates.npz`; the application loads that file with
  NumPy and never draws or reads text with another library.
- **Second feature** (`t3/features.py`), used only when the two best scores are
  within 0.15: the **hole count** for any two letters with a different number of
  holes (B/S, B/E, P/F…), and one measured shape detail per same-hole pair —
  Q's tail (O/Q), D's square left corners (O/D, Q/D), L's foot (I/L), the bottom
  width (U/V), G's bar (C/G). Expected values come from the template bank, not
  from hand-set thresholds. It replaced an earlier generic re-ranking that
  *lowered* held-out accuracy (92.0 % → 90.3 %).
- **Orientation search**: the grid is read at 0/90/180/270°; the reading with
  the most words wins (confidence only breaks ties, since N, S, Z, H, O, X look
  the same upside down). Letters, confidence, candidates and word cells are all
  returned in the input grid's coordinates, so frames can be voted cell by
  cell and the overlay is drawn in the right place on a turned page.
- **Search engine** (`t3/search.py`, `search_words`): for every word of the
  list — found / found with doubt / not found, start cell, direction name,
  ordered cell list, and **every occurrence**. A word repeated in the list is
  reported once; crossing words share cells; a palindrome is one occurrence,
  not two.
- **Tolerant search**: only when the exact search fails; at most 2
  substitutions and never more than a third of the word; a letter is changed
  only in a **low-confidence cell** (read score < 0.7, the word's letter in the
  cell's top-3 and within 0.15). Such words are reported as *found with doubt*.
  The app runs it on the voted grid (the voter keeps the top-3 candidates too).
  On the 8 bundled photos it claims `ROBOT` (not in the grid) on none, and 1 of
  16 000 random words / 3 of 2 672 one-letter decoys.

Measured (`python -m ar_wordsearch.t3.evaluate`, files in `results/`):

| Test set | Cells | Top-1 | Top-3 | Without second feature |
|---|---|---|---|---|
| Real photos of `example_1` (8 photos, full T1→T2→T3) | 800 | **96.9 %** | 98.6 % | 97.6 % |
| Held-out fonts + noise + blur | 640 | **92.2 %** | 99.8 % | 92.2 % |

Outputs: `results/t3_confusion_photos.json|csv`, `results/t3_confusion_matrix.json|csv`,
`results/t3_error_analysis.md` (every misread cell with its top-3), and the
gallery `experiments/t3_errors.png`.

Since the 21 printed fonts were added to the bank, the second feature no longer
adds accuracy: it changes nothing on the held-out fonts and costs 0.7 points on
the photos. The held-out Hershey fonts also dropped from 94.1 % to 92.2 %,
because the printed templates now compete for those thin strokes; in exchange
the Georgia and Courier puzzles went from 1/8 to 7/8 words.

**Error analysis** (25 errors on the photos; 14 of them on `on_table.jpg`; the per-cell list is in `results/t3_error_analysis.md`):

1. **Edge cells** (`maeel` (9,9), (7,9); `user_angle` (6,9), (7,9), (8,9),
   (9,8), (9,9); `on_table` row 0) — the page curves up on the right and the
   letter runs into the frame line, so part of it is cut: C/P/S read as I, W as V.
2. **Confusable pairs on the far photo** (`on_table`: D→O ×3, C→G ×2, S→B ×2,
   G→O ×2) — about 20 px per cell at a steep angle; blur rounds D's corners and
   closes C's mouth. The right letter is in the top-3 for most of them.
3. **Empty cells** (`maeel` (8,7), (8,9), `user_angle` (8,6)) — a shadow on the
   bottom-right corner: the threshold keeps only fragments shorter than the
   minimum letter height, so the cell is reported empty rather than guessed.
4. **Q→O** (`image_14c161d7` (0,5)) — Q's tail is three or four pixels after
   thresholding. The tolerant search can still recover a word through that cell.

### T4 — Tracking and robustness
Five-state machine **SEARCH → LOCK → READ → TRACK → LOST** (shown top-left on
screen):

| State | What runs | Leaves to |
|---|---|---|
| SEARCH | full T1+T2 detection | LOCK when a grid is found |
| LOCK | detection; 3 consecutive detections must agree | READ (or SEARCH after 4 misses) |
| READ | optical-flow tracking; T3 reads **only sharp and steady frames** until 3 are voted | TRACK |
| TRACK | optical-flow tracking only; a paper-swap check | LOST when tracking fails |
| LOST | overlays hidden, detection runs | LOCK if found again, else SEARCH |

- **Tracking**: Lucas-Kanade (`calcOpticalFlowPyrLK`) on up to 120 points seeded
  inside the grid; the pose is the **RANSAC homography from the key frame**
  (where the points were seeded) to the current frame. Points that become
  RANSAC outliers (a hand) are dropped. *Fixed in this review:* the old tracker
  chained frame-to-frame homographies and smoothed each step, so half of every
  movement was lost — the overlay drifted ~20 px. Now: 0.3 px median.
- **Re-detection**: when the surviving points fall under 60 % of the key frame or
  the reprojection error rises above 1.5 px, one full detection is run and the
  pose is re-anchored if it agrees. Under 40 % of the points, or an error above
  3 px, the pose is dropped (LOST).
- **Full detection ratio**: 3 % of frames in a still scene, 3–5 % while moving
  (spec: ≤ 20 %), including the T5 accuracy check.
- **Temporal stability**: blur is measured on the page itself (variance of the
  Laplacian) against the page's own usual sharpness; blurred frames update
  neither the pose nor the votes. Reading also waits until the page moves less
  than 1 % of its diagonal per frame. After 2 blurred frames in a row the
  overlay is hidden; after 8 the pose is dropped.
- **Voting**: each cell's letter is the one with the highest summed confidence
  over 3 frames (`LetterVoter`), which also keeps the top-3 candidates.
- **Search only when the letters change**: a new reading is compared with the
  last one; identical letters reuse the previous word results.
- **Paper swap**: every 10 TRACK frames (and at once when the tracker suddenly
  loses ≥ 10 % of its points) every cell is compared with the cell that was read
  (16×16 correlation; same cell ≥ 0.96, a different letter 0.66 median). More
  than half the cells changed → the page is found and read again.
- **Lighting**: background normalisation + CLAHE + adaptive threshold before
  tracking and reading. *Fixed in this review:* the dark-on-light / light-on-dark
  test used a global Otsu split, which took a deep shadow over half the page for
  "bright ink" and inverted the page; it now compares each pixel with its local
  surroundings.

Measured (`python -m ar_wordsearch.t4_experiments all`, files `results/t4_*.json|csv`,
pictures `experiments/t4_*.jpg`). The scenes are synthetic so the true pose and
letters are known in every frame: the page is projected into 1280×720 with a
pinhole camera (f = 1000 px), on a textured table, with camera blur and noise.

| Hand over the moving page (cells covered, mean / max) | Frames tracked | Pose drift median / max | Words shown |
|---|---|---|---|
| 0 % | 100 % | 0.22 / 0.37 px | 8 |
| 14 % / 20 % | 100 % | 0.36 / 0.50 px | 8 |
| 17 % / 24 % | 100 % | 0.27 / 0.44 px | 8 |
| **24 % / 31 %** | **100 %** | 0.39 / 1.27 px | 8 |
| 35 % / 43 % | 100 % | 0.30 / 1.09 px | 7 |

| Limit (reading correct = right grid size, ≥ 95 % letters, all 8 words) | Result |
|---|---|
| **Smallest cell** (page facing the camera) | **15 px** (95 %, all words; 13 px: 62 %, 6 words) |
| **Largest tilt**, top edge away (about the horizontal axis) | **55°** (60°: 85 %, 5 words) |
| **Largest tilt**, about the vertical axis | **50°** (55°: 91 %, 7 words) |
| In-plane rotation, 0–345° in 15° steps | **24 / 24** |
| Real photos (`data/`) | 43–105 px cells: 94–100 %; `on_table.jpg`, ~20 px and seen at a steep angle: 85 % |

The real photos say the practical smallest cell is larger than the synthetic
15 px: real blur and JPEG noise cost more. Keep the cells at **≥ 25–30 px** in
the demo (about 30–40 cm from a 720p webcam for this page).

| Scenario | Result |
|---|---|
| Still scene, 150 frames | detection on 3 % of frames, 3 reads, 1 word search |
| Moving + 4 shakes (24 blurred frames) | all 24 detected and skipped, **0 reads on blurred frames**, detection 6.7 % |
| Moving shadow + uneven light | tracked 97 % of frames, 8 words |
| New page put in place of the old one | swap confirmed by 3 checks, new words (`ROBOT`, `EDGE`, `CAMERA`) after 7 frames, 0 frames of old words on the new page |
| Page taken away, new page brought | new words 7 frames after the page is back; the old lines stay 2 frames after the page vanishes (the two-blurred-frame grace) |
| Same page taken away and brought back | recognised by its cell signature: 8 words again after 2 frames, no new read and no new search |

### T5 — AR projection and integration
- **Overlay layer** (`t5/overlay.py`, `OverlayLayer`): a canvas the size of the
  warped grid. Every found word is one **thick, semi-transparent line** (0.62
  of a cell wide, 50 % opacity) in its own colour, through the centres of its
  cells from the first letter to the last, with **rounded ends**. The canvas is
  **rebuilt only when the results change** (1 rebuild in 150 frames).
- **Projection**: the canvas is warped onto the frame with the **inverse
  homography** of the smoothed pose and blended into the camera frame itself
  (only the grid's bounding box is warped: ~6 ms). `--mirror` flips a
  front-camera image first, so the lines and the text stay correct.
- **Pose smoothing**: the displayed corners follow the tracked ones with a gain
  that grows with the distance between them (like a "1-euro" filter): a still
  page does not jitter, and a moving one is not trailed.
- **Status bar** on the frame: the state (coloured), FPS, reprojection error,
  the found words **in the colour of their line** (`?` = found with doubt) and
  the words not found **in grey, struck through**.
- **Occlusion** (`t5/occlusion.py`): when the page is read, the grid is stored
  as a small reference (16 px per cell). Each frame is compared with it by
  local normalised cross-correlation in a one-cell window; NCC ignores
  brightness changes (a shadow), but drops where a hand or a pen hides the
  letters. The lines are cut there, so they **stop at the hand**
  (`experiments/t5_hand_45_unmasked.jpg` vs `t5_hand_45_masked.jpg`).
- **Reprojection error at the grid corners**: measured against the true
  corners in the synthetic scenes, and checked live in the app with one T2
  detection every 60 TRACK frames (shown in the debug panel).
- **Integration**: `python -m ar_wordsearch --source 0 --words data/words.txt`;
  `--debug` or key `d` opens the debug panel (pose, points, rectified grid with
  the covered area in red, counters); key `r` resets.
- *Fixed in this review (T2):* the frame contour sometimes followed the
  **outer** edge of the printed border (camera frames) and sometimes the inner
  one (the full-size page), so the cells were offset by half the border width
  (~5 px at the corners). `snap_to_inner_edge` now always moves the corners to
  the inner edge, where the cells start.

Measured (`python -m ar_wordsearch.t5_experiments all` → `results/t5_projection.json`):

| Reprojection error at the grid corners | Median | 95th pct |
|---|---|---|
| Still page (tilted 10°) | 0.90 px | 0.90 px |
| Moving page | 0.89 px | 1.10 px |
| Moving page, hand over 24 % of the cells | 0.93 px | 1.23 px |
| Page tilted 0–30° | 0.84–1.06 px | ≤ 1.07 px |
| Page tilted 40–50° | 3.2–3.3 px | ≤ 3.3 px |
| Live check in the app (T2 vs projected corners), still / moving | 0.05 / 2.8 px | — |

| Lines and the hand | Line pixels on the hand | Visible line kept |
|---|---|---|
| Hand over ~8 % of cells, no mask | 4.4 % | — |
| Hand over ~8 % of cells, **mask** | **0.04 %** | 97.6 % |
| Hand over ~24 % of cells, no mask | 23.1 % | — |
| Hand over ~24 % of cells, **mask** | **0.22 %** | 94.9 % |
| Moving shadow, no hand | 0 % of the grid marked covered | all 8 words drawn |

---

## Measured results

All numbers below were produced by the commands in this repository on the
bundled images (see `results/`).

| Metric | Value | Command |
|--------|-------|---------|
| Median FPS @ 1280×720 | **33.5** (mean 19.3, p95 135 ms); 39–51 on `clip.mp4` | `python -m ar_wordsearch.benchmark` |
| Full T2 detection ratio | **5.0 %** of frames (3 % in a still scene) | same / `t4_experiments stability` |
| Letters, top-1 accuracy (8 real photos) | **96.9 %** | `python -m ar_wordsearch.t3.evaluate` |
| Letters, top-1 accuracy (held-out fonts) | **92.2 %** (top-3 99.8 %) | same |
| Smallest cell read correctly | **15 px** (synthetic; real photos ≥ 25–30 px advised) | `python -m ar_wordsearch.t4_experiments limits` |
| Largest tilt read correctly | **55°** (horizontal axis), **50°** (vertical axis) | same |
| Reprojection error at the grid corners | **0.9 px** median, 1.2 px p95 (moving, with a hand) | `python -m ar_wordsearch.t5_experiments accuracy` |
| Word lines drawn on a hand | **0.22 %** of line pixels (23 % without the mask) | `t5_experiments occlusion` |
| Hand over the page, tracking kept | up to **43 %** of the cells (synthetic); lines shown in 231/260 hand frames of a real clip | `t4_experiments occlusion` |
| Words found on `data/example_1.png` | 8 / 10 | `--headless` |

`results/t3_confusion_matrix.json|csv` (held-out fonts) and
`results/t3_confusion_photos.json|csv` (real photos) — full matrices; on held-out
fonts the dominant errors are `D→O` and `Q→O` (12 each of 640 cells, from script
and italic fonts), on photos the errors spread over edge cells and the smallest
grid (see the T3 error analysis above).

---

## Package layout

```
ar_wordsearch/
├── __main__.py            # `python -m ar_wordsearch` (T1→T5) and --task t1
├── t5_pipeline.py         # integrated pipeline + headless runner + CLI
├── benchmark.py           # FPS / detection-limit benchmark (results/*.json)
├── t1_experiments.py      # T1 filters / thresholds / snapshot accuracy
├── t4_experiments.py      # T4 occlusion, limits, paper swap, blur, lighting
├── t5_experiments.py      # T5 corner reprojection error, lines vs hand, canvas
├── preprocess.py          # T1 filters, thresholds, PSNR
├── video_source.py        # T1 camera/video/folder/still source
├── t2/                    # grid frame, corners, homography, dims, cells, density
├── t3/
│   ├── glyphs.py          # glyph normalisation + template bank
│   ├── features.py        # holes / aspect / profiles, prototypes, re-ranking
│   ├── recognize.py       # top-3 matching, orientation search, solve_grid
│   ├── search.py          # per-word report: exact + tolerant, all occurrences
│   └── evaluate.py        # confusion matrices (held-out fonts + photos), error analysis
├── t4/
│   ├── tracker.py         # 5-state tracker, LK + RANSAC, reprojection error
│   ├── stability.py       # motion-blur gate + letter voting
│   └── lighting.py        # background normalisation, CLAHE, adaptive threshold
└── t5/
    ├── projection.py      # inverse-homography projector
    ├── occlusion.py       # covered-area map (local NCC vs the read grid)
    └── overlay.py         # word-line canvas, projection, status bar, debug panel
```

---

## Tests

```bash
python -m pytest tests -q          # 118 tests
python -m pytest tests/test_t4.py -v   # tracking state machine, LK+RANSAC, voting
```

The suite covers the state machine, optical-flow accuracy, occlusion, motion
blur, voting, homography round-trip, top-3 candidates, confusion features,
orientation search, tolerant search, overlay visibility and the unified CLI.

---

## Notes / limitations

- `data/example_2.jpg` is too blurred for a stable T2 detection; the pipeline
  reports `no grid` there instead of inventing one.
- The live demo needs a camera; in a headless environment use `--headless` or a
  video file. The benchmark replays a still image as a moving sequence, which is
  how the FPS numbers above were measured.
- `Q` vs `O` and `D` vs `O` remain the hardest pairs (see the confusion
  matrices); the tolerant search can recover a word when such a cell was read
  with low confidence and the right letter is in its top-3.
