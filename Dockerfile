# Build the pinned serving dependencies separately from the minimal runtime.
FROM python:3.11.9-slim-bookworm AS builder

ENV VIRTUAL_ENV=/opt/venv
ENV PATH="\${VIRTUAL_ENV}/bin:\${PATH}"

RUN python -m venv "\${VIRTUAL_ENV}"
COPY requirements-serve.txt /tmp/requirements-serve.txt
RUN pip install --no-cache-dir --upgrade pip==24.3.1 \
    && pip install --no-cache-dir -r /tmp/requirements-serve.txt

FROM python:3.11.9-slim-bookworm AS runtime

ENV VIRTUAL_ENV=/opt/venv
ENV PATH="\${VIRTUAL_ENV}/bin:\${PATH}"
ENV PYTHONPATH=/app/src
ENV PYTHONUNBUFFERED=1
ENV PYTHONDONTWRITEBYTECODE=1
ENV PORT=8080
ENV PROJECT_ROOT=/app

RUN apt-get update \
    && apt-get install --no-install-recommends -y libgomp1 \
    && rm -rf /var/lib/apt/lists/* \
    && useradd --system --uid 10001 --create-home --home-dir /home/creditguard creditguard \
    && mkdir -p /app/models /app/data/prediction_log \
    && chown -R creditguard:creditguard /app /home/creditguard

WORKDIR /app
COPY --from=builder /opt/venv /opt/venv
COPY --chown=creditguard:creditguard src/serving /app/src/serving
COPY --chown=creditguard:creditguard src/common /app/src/common
COPY --chown=creditguard:creditguard models/ /app/models/

USER creditguard

EXPOSE 8080

HEALTHCHECK --interval=30s --timeout=3s --start-period=20s --retries=3 \
    CMD python -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:' + __import__('os').getenv('PORT', '8080') + '/health', timeout=2)"

CMD ["sh", "-c", "exec uvicorn serving.app:create_app --factory --host 0.0.0.0 --port \${PORT:-8080}"]
