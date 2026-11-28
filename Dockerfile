# Multi-stage Python 3.11 runtime with dependencies isolated from the source tree.
FROM python:3.11-slim-bookworm AS builder

ENV VIRTUAL_ENV=/opt/venv
ENV PATH="${VIRTUAL_ENV}/bin:${PATH}"

RUN python -m venv "${VIRTUAL_ENV}"
COPY requirements-serve.txt /tmp/requirements-serve.txt
RUN pip install --no-cache-dir --upgrade pip==24.3.1 \
    && pip install --no-cache-dir -r /tmp/requirements-serve.txt

FROM python:3.11-slim-bookworm AS runtime

ENV VIRTUAL_ENV=/opt/venv
ENV PATH="${VIRTUAL_ENV}/bin:${PATH}"
ENV PYTHONPATH=/app/src
ENV PYTHONUNBUFFERED=1
ENV PYTHONDONTWRITEBYTECODE=1
ENV PROJECT_ROOT=/app
ENV PORT=8080

RUN apt-get update \
    && apt-get install --no-install-recommends -y libgomp1 \
    && rm -rf /var/lib/apt/lists/* \
    && useradd --system --uid 10001 --create-home --home-dir /home/creditguard creditguard \
    && mkdir -p /app/models /app/data/prediction_log /app/scripts \
    && chown -R creditguard:creditguard /app /home/creditguard

WORKDIR /app
COPY --from=builder /opt/venv /opt/venv
COPY --chown=creditguard:creditguard src/serving/ /app/src/serving/
COPY --chown=creditguard:creditguard scripts/bootstrap_render_model.py /app/scripts/bootstrap_render_model.py

USER creditguard

EXPOSE 8080

HEALTHCHECK --interval=30s --timeout=3s --start-period=20s --retries=3 \
    CMD python -c "import urllib.request,os; urllib.request.urlopen('http://127.0.0.1:' + os.getenv('PORT','8080') + '/health', timeout=2)"

CMD ["sh", "-c", "python /app/scripts/bootstrap_render_model.py && exec uvicorn serving.app:app --host 0.0.0.0 --port ${PORT:-8080}"]
