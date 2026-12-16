FROM python:3.13-slim

ENV PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    WATERCAM_CONFIG=/config/watercam.toml \
    WATERCAM_DATA=/data

WORKDIR /app
COPY pyproject.toml README.md ./
COPY watercam ./watercam
RUN pip install . && useradd --uid 1000 --create-home watercam

USER watercam
VOLUME ["/config", "/data"]
EXPOSE 8080
HEALTHCHECK --interval=30s --timeout=5s --start-period=30s \
  CMD python -c "import urllib.request,sys; urllib.request.urlopen('http://127.0.0.1:8080/api/status', timeout=4)" || exit 1
ENTRYPOINT ["python", "-m", "watercam"]
CMD ["serve"]
