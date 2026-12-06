# GaugeBench Technical Report

## Application and Failure Impact

Analog gauges and mechanical utility dial meters remain standard instrumentation across industrial plants, water/gas/electric utilities, and clinical oxygen systems. Automated reading from fixed cameras or inspection drones must resolve needle orientation relative to tick marks, interpret linear, dual-unit, and logarithmic scales, withstand glare, blur, and off-axis perspective tilt, and abstain when physical obstructions hide the needle tip.

In these settings, a one-minor-tick misread can mask an overpressure excursion or misbill a utility customer, while a confident numeric hallucination on an occluded dial is worse than returning `cannot_determine`.

## Design Decisions

- **Single analytical coordinate mapping:** `value_to_angle` and `angle_to_value` in `gaugebench/gen/gauge.py` define a clockwise-from-12-o'clock coordinate system (`225°` to `495°`) shared identically by tick rendering, needle polygon rendering, CV verification, and ground-truth computation. No model ever generates reference answers.
- **Deterministic 2x supersampled rendering:** Gauges, panels, and utility meters render at `2048px` with `matplotlib`'s bundled `DejaVuSans` TrueType fonts and downscale via Lanczos filtering to `1024px`, eliminating host OS font drift between Windows and Linux Docker environments.
- **Coupled geometric augmentation:** `gaugebench/gen/augment.py` builds a single 3x3 homography combining perspective tilt (`0°–45°`) and in-plane rotation (`±18°`) and applies that exact matrix to the RGB image, the binary needle mask, the tick-label bounding boxes, the dial center, and the needle tip coordinates before photometric degradation (defocus or motion blur, glare, brightness scaling, Gaussian noise, and JPEG artifacts).
- **Alternating utility dial physics:** Mechanical utility dial meters (`T5`) omit idler gears between adjacent shafts, causing neighboring dials to alternate between `CW` and `CCW`. `gaugebench/gen/dial_meter.py` drives every dial continuously from a single floating-point accumulation value (`total_value / 10^place % 10`) and pairs it with the standard right-to-left carry rule (`read_dials_by_standard_rule`).
- **Content-addressed replay cache:** `gaugebench/eval/cache.py` keys every API response by `sha256(litellm_id + image_bytes + prompt_text)`. Non-error responses (including deterministic JSON formatting failures) are persisted so `--replay` reproduces evaluation and scoring offline with zero API calls.

## Assumptions

- `T4` multi-gauge panels fix `min_val = 0` on every sub-gauge so "closest to its maximum (fraction)" (`value / max_val`) is unambiguous across differing units and full-scale ranges, with a guaranteed `>= 0.08` margin between the top two gauges.
- `T2` dual-ring scales assume multiplicative unit conversions (`PSI <-> bar`, `kPa <-> PSI`, `bar <-> kPa`, `m/s <-> km/h`, `L/min <-> GPM`).
- `T6` rate-of-change tasks propagate a `0.5 * minor_tick` reading bound per frame, giving exact worst-case rate tolerance `(0.5 + 0.5) * minor_tick / interval_min`.
- `T3` red-zone items enforce a `0.8 * minor_tick` separation from the red threshold except on explicitly tagged `boundary_case` items (`0.18–0.35 * minor_tick`).

## Reused Libraries

Pinned in `pyproject.toml`: `click==8.5.1` (CLI), `pillow==13.0.0` (2D rendering), `numpy==2.4.6`, `scipy==1.17.1`, `opencv-python-headless==5.1.0.95` (homography warps and Hough-line CV solver), `easyocr==1.7.2` + `torch==2.15.0` / `torchvision==0.29.2` (tick-label OCR validation), `litellm==1.112.2` (unified async model client), `pyyaml==6.0.4`, `matplotlib==3.11.2`, `pandas==3.1.2`, `scikit-learn==1.9.1` (logistic psychometric fits and Cohen's kappa), `streamlit==1.68.0` (interactive dashboard), `python-dotenv==1.2.4`, `pytest==9.2.0`, `ruff==0.17.6`.

## Models Evaluated and Quota Constraints

All model identifiers were verified against live provider listings at evaluation time (`2026-12-06`):

- `gemini_35_lite` (`gemini/gemini-3.5-flash-lite`): evaluated on `165` stratified items (`555` calls across `standard`, `text_only`, `zoom`, `probe_minor_tick`, `probe_bracket`; `T6` capped at `15` after hitting Google AI Studio's `500` RPD free-tier quota).
- `gemini_31_lite` (`gemini/gemini-3.1-flash-lite-preview`): evaluated on `120` stratified items (`400` calls across all `6` tasks and all `5` conditions).
- `gemini_31_ga` (`gemini/gemini-3.1-flash-lite`): evaluated on `42` items (`154` calls across `T1`–`T5` before exhausting the shared `3.1-flash-lite` daily quota).
- `nemotron_vl` (`openrouter/nvidia/nemotron-3.5-super-vl:free`): open-weight VLM evaluated on `T1`, `T2`, and `T4` (`16` cached calls across `standard`, `text_only`, and `zoom`) within OpenRouter's `50` requests/day free-tier limit.
- `hybrid_cv` (`local/hybrid-cv-ocr-v1`, `gaugebench/solver/hybrid_cv.py`): zero-cheat pixel-only geometry-rectified CV + masked-annulus EasyOCR mitigated pipeline evaluated on the exact `120`-item stratified split (`240` cached calls across `standard` and `text_only`). It takes only `(image_paths, question, task_type)`, rectifies perspective ellipses/quads, aligns dial rotation via the bottom gap, masks occluded needle tips, calibrates linear/log scales via masked-annulus EasyOCR + RANSAC, and de-ellipses alternating `CW`/`CCW` `T5` dials (`89.2%` standard accuracy, `100.0%` at `d=1..3`, `100.0%` on counterfactual pairs, `0.050` ECE, `0` unanswerable hallucinations).

Earlier connectivity checks confirmed `openrouter/anthropic/claude-sonnet-5.5` and `openrouter/openai/gpt-5.4-mini` work via LiteLLM (`1.14s–2.25s`), but `OPENROUTER_API_KEY` had `total_credits: 0` and returned `402 This request requires more credits` on multi-image batches, preventing full sweeps of Claude and GPT under available credentials. Similarly, `gemini/gemini-3.5-flash` and `gemini/gemini-3-flash-preview` hit `20` RPD free-tier caps, and `gemini/gemma-4-31b-it` returned `503 UNAVAILABLE` during the sweep.

## Variation and Difficulty Strategy

The frozen dataset (`600` items, `100` per task `T1`–`T6`, `seed=42`) distributes items evenly across difficulties `1`–`5`, plus `5` occluded unanswerable controls per task (`30` total) and `25` counterfactual pairs (`50` `T1` items shifted by exactly `±1` minor tick). Augmentation intensity scales monotonically with difficulty:

- `d=1`: upright, clean render, no blur/glare/noise.
- `d=2`: `3°–10°` perspective, `±5°` rotation, light blur (`<=0.5`), JPEG `85–95`.
- `d=3`: `10°–20°` perspective, `±10°` rotation, blur `0.4–1.1` or `5px` motion blur, glare `0.08–0.22`, JPEG `70–85`.
- `d=4`: `20°–33°` perspective, `±15°` rotation, blur `0.6–1.1` or `5–7px` motion blur, glare `0.16–0.30`, noise `5–9`, JPEG `58–76`.
- `d=5`: `32°–45°` perspective, `±18°` rotation, blur `0.9–1.5` or `5–7px` motion blur, glare `0.24–0.40`, noise `6–11`, JPEG `50–70`, heavy background clutter.

## Independent Reference Validation

No evaluated VLM is involved in generating or checking ground truth (`VALIDATION.md` and `samples/validation_report.json`):

1. **Solvability (`600/600`):** Verifies `needle_mask` pixel support within `14px` of the transformed `needle_tip_xy` for answerable items and verifies zero visible tip pixels for occluded controls.
2. **EasyOCR tick legibility (`380/380`, mean recall `0.964`):** Requires `>= 60%` exact recognition of expected tick labels; `11` initial draws (`recall 0.22–0.57`) were rejected, saved to `samples/rejected/`, and regenerated.
3. **Hough-line CV solver (`67/76`, `88.2%`):** Independent OpenCV `HoughLinesP` needle angle extraction + analytical `angle_to_value` inversion on `difficulty <= 2` linear gauges.
4. **Mutation suite (`12/12 PASS`):** Verifies scorer rejection of off-by-one tick, wrong ring, wrong unit, wrong letter, and swapped-digit mutants, plus exact reference/mask shifts on `+1` minor-tick image mutations.
5. **Human audit (`samples/audit_sample.csv`):** Stratified 50-item export across `T1`–`T6` paired with `python -m gaugebench.validate.audit` (exact agreement and Cohen's kappa).
6. **Dataset freeze:** `sha256` hash over canonical `tasks.jsonl` and image bytes (`a5243ca892ded7060738e77adf4ff0afbda24daa1f571a5ec8bc6e988753fe4c`).

## AI Coding Tools Note

Development of GaugeBench was assisted by the Google Antigravity coding agent for module scaffolding, test authoring, and validation debugging. All generators, validators, evaluation outputs, figures, and metrics reported in `VALIDATION.md` and `FINDINGS.md` were executed and verified directly via `pytest`, `ruff`, `gaugebench validate`, `gaugebench eval`, and `gaugebench analyze`.
