# The web service only. Training and the scheduled jobs never run in this image.
#
#   docker build -t b311-service .
#   docker run --rm -p 127.0.0.1:7860:7860 -v "$PWD/fixture/bundle:/bundle:ro" -e B311_BUNDLE_DIR=/bundle b311-service
#
# The model is not baked in. The service downloads the bundle the daily job publishes, checks its
# signature and hashes. Managed hosts also require the approved source revision and current pointer.
FROM python:3.11-slim-bookworm

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    OMP_NUM_THREADS=1 \
    PORT=7860 \
    B311_BUNDLE_CACHE=/tmp/b311-bundles

# libgomp1: LightGBM's threading library. One thread is enough for a table of a few thousand rows,
# and on a shared host more threads than the CPU allowance only wait for each other.
RUN apt-get update \
    && apt-get install -y --no-install-recommends libgomp1 \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app
COPY requirements/serving.txt requirements/serving.txt
RUN pip install -r requirements/serving.txt

COPY b311 b311

# Run as an ordinary user. Nothing is written outside the bundle cache.
RUN useradd --create-home --uid 1000 app
USER app

EXPOSE 7860
CMD ["python", "-m", "b311.serving.app", "--host", "0.0.0.0"]
