# The runtime expects an explicitly mounted, signed release.
FROM python:3.11-slim-bookworm AS runtime
ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
RUN apt-get update && apt-get install -y --no-install-recommends libgomp1 \
    && rm -rf /var/lib/apt/lists/* && useradd --uid 10001 --create-home resident
WORKDIR /app
COPY requirements/serving.txt requirements/serving.txt
RUN python -m pip install -r requirements/serving.txt && python -m pip check
COPY b311/ b311/
USER 10001
EXPOSE 7860
HEALTHCHECK --interval=30s --timeout=3s --start-period=30s --retries=3 CMD ["python", "-c", "from urllib.request import urlopen; urlopen('http://127.0.0.1:7860/readyz', timeout=2).close()"]
CMD ["python", "-B", "-m", "b311.serving.app", "--release-dir", "/run/release", "--key-file", "/run/verification/key", "--host", "0.0.0.0", "--port", "7860"]

# Default build for local review. Ephemeral demonstration data only.
FROM runtime AS example
USER root
COPY requirements/dev.txt requirements/dev.txt
RUN python -m pip install -r requirements/dev.txt && python -m pip check
COPY tests/__init__.py tests/synthetic.py tests/worlds.py tests/
COPY benchmarks/service/invented_release.py benchmarks/service/
COPY deploy/container_example.py deploy/
USER 10001
CMD ["python", "-I", "-B", "deploy/container_example.py"]
