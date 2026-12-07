# syntax=docker/dockerfile:1
# --- builder: resolve and install pinned dependencies into a venv -------------------------
FROM python:3.12-slim AS builder
ENV PIP_NO_CACHE_DIR=1 PIP_DISABLE_PIP_VERSION_CHECK=1
WORKDIR /build
RUN python -m venv /opt/venv
ENV PATH="/opt/venv/bin:$PATH"
COPY requirements.lock .
RUN pip install -r requirements.lock
COPY pyproject.toml README.md ./
COPY src ./src
RUN pip install --no-deps .

# --- runtime: small image, non-root user, healthcheck --------------------------------------
FROM python:3.12-slim
ENV PYTHONUNBUFFERED=1 \
    PATH="/opt/venv/bin:$PATH" \
    RECSYS_ARTIFACT_DIR=/app/artifacts \
    STREAMLIT_BROWSER_GATHER_USAGE_STATS=false
RUN useradd --create-home --uid 10001 appuser
WORKDIR /app
COPY --from=builder /opt/venv /opt/venv
COPY app.py ./
COPY assets ./assets
COPY .streamlit ./.streamlit
# Generated artifacts (from `dvc pull`/`make pipeline`, or `make demo` for the sample set).
# Pass a different directory with: --build-arg ARTIFACTS=artifacts/sample
ARG ARTIFACTS=artifacts
COPY ${ARTIFACTS} /app/artifacts
RUN chown -R appuser:appuser /app
USER appuser
EXPOSE 8000
HEALTHCHECK --interval=30s --timeout=5s --start-period=40s --retries=3 \
  CMD python -c "import urllib.request,sys; sys.exit(0 if urllib.request.urlopen('http://localhost:8000/_stcore/health').status == 200 else 1)"
CMD ["streamlit", "run", "app.py", "--server.port=8000", "--server.address=0.0.0.0"]
