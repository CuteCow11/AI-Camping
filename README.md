# GaugeBench

Deterministic synthetic benchmark for evaluating multimodal vision-language models on analog gauges and utility dial meters.

## Layout

- `gaugebench/gen/`: PIL gauge, alternating CW/CCW dial meter, multi-gauge panel, homography augmentations, and task suite (`T1`–`T6`).
- `gaugebench/validate/`: needle-tip solvability, EasyOCR tick legibility, Hough-line CV solver, answer/image mutation tests, and 50-item audit export.
- `gaugebench/solver/`: pixel-only hybrid CV + masked-annulus EasyOCR mitigated baseline (`hybrid_cv.py`).
- `gaugebench/eval/`: LiteLLM async client with exponential backoff, JSON repair retry, `local_cv` solver integration, and `sha256(model + image bytes + prompt)` disk cache.
- `gaugebench/analysis/`: tolerance scorer, error taxonomy, logistic psychometric curves, calibration ECE/reliability, and `FINDINGS.md` generator.
- `gaugebench/app/`: Streamlit evaluation dashboard (`dashboard.py`) and integrated HTTP + REST inference server (`server.py`).
- `frontend/`: React + Vite web console (`gaugebench web`) serving the 6-page dashboard, validation explorer, and live `hybrid_cv` playground.
- `configs/`: `gen.yaml` (600-item generation recipe) and `models.yaml` (model endpoints and stratified eval limits).
- `samples/`: frozen `tasks.jsonl`, contact sheets (`contact_T1.png`–`contact_T6.png`), `validation_report.json`, `audit_sample.csv`, `predictions.jsonl`, and `figures/`.
- `cache/`: committed response cache enabling offline `--replay`.

## Setup

Requires Python 3.11:

```bash
python -m venv .venv
source .venv/bin/activate  # Windows: .venv\Scripts\activate
pip install -e ".[dev]"
```

For live model evaluation, add provider keys to `.env` (for example `GEMINI_API_KEY` and `OPENROUTER_API_KEY`). No API keys are required for `--replay`.

## Usage

Run unit tests and linter:

```bash
pytest tests/
ruff check gaugebench tests
ruff format --check gaugebench tests
```

Run the full pipeline from the committed cache (no API keys required):

```bash
python -m gaugebench all --n 600 --seed 42 --replay
# or via Makefile:
make replay
```

Individual subcommands via the `gaugebench` CLI:

```bash
gaugebench generate --n 600 --seed 42 --task all
gaugebench validate
gaugebench eval --condition all --replay
gaugebench analyze
gaugebench web --port 8000       # Integrated React + API server (build frontend/ first)
gaugebench dashboard --port 8501 # Streamlit dashboard
```

Build and run the React frontend in `frontend/`:

```bash
cd frontend
npm install
npm run build   # outputs to frontend/dist/ served by `gaugebench web`
npm run dev     # optional Vite hot-reload on :5173 proxied to `gaugebench web` on :8000
```

Human audit agreement script (once `rater_a` and `rater_b` columns in `samples/audit_sample.csv` are filled):

```bash
python -m gaugebench.validate.audit samples/audit_sample.csv
```

## Docker Clean-Machine Verification

```bash
docker build -t gaugebench .
docker run --rm gaugebench
```

The container runs `pytest tests/` followed by `make replay` (`python -m gaugebench all --n 600 --seed 42 --replay`) offline.
