FROM python:3.11-slim

WORKDIR /app

RUN apt-get update && apt-get install -y --no-install-recommends \
    libglib2.0-0 \
    libgl1 \
    make \
    && rm -rf /var/lib/apt/lists/*

ENV LITELLM_LOCAL_MODEL_COST_MAP=True \
    PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1

COPY pyproject.toml ./
COPY gaugebench ./gaugebench
COPY configs ./configs
COPY tests ./tests
COPY Makefile ./

RUN pip install --no-cache-dir -e ".[dev]" \
    && python -c "import easyocr; easyocr.Reader(['en'], gpu=False, verbose=False)"

COPY samples ./samples
COPY cache ./cache
COPY README.md TECHNICAL.md VALIDATION.md FINDINGS.md ./

CMD ["sh", "-c", "pytest tests/ && make replay"]
