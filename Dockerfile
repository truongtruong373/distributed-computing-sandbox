# Images of the split learning client and server, built by docker-compose.yml.
# The "server" and "client" stages share the base stage.

FROM python:3.14-slim AS base
WORKDIR /app
ENV PYTHONUNBUFFERED=1

# CPU build of PyTorch: much smaller than the default one with CUDA
RUN pip install --no-cache-dir torch==2.13.0 --index-url https://download.pytorch.org/whl/cpu
RUN pip install --no-cache-dir numpy==2.3.5 pika==1.4.1

# tc, used by docker-compose.limits.yml to limit the bandwidth
RUN apt-get update && apt-get install -y --no-install-recommends iproute2 \
    && rm -rf /var/lib/apt/lists/*


# The server has no data, so it needs neither torchvision nor dataset/
FROM base AS server
COPY model/ model/
COPY split_learning/ split_learning/
COPY config.toml ./
CMD ["python", "-m", "split_learning.server"]


FROM base AS client
RUN pip install --no-cache-dir torchvision==0.28.0 --index-url https://download.pytorch.org/whl/cpu
COPY model/ model/
COPY split_learning/ split_learning/
COPY dataset/ dataset/
COPY config.toml ./
CMD ["python", "-m", "split_learning.client"]
