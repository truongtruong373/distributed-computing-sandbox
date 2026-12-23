# Images of the split learning coordinator, server and clients, built by
# docker-compose.yml. All three stages start from the base stage; "client" and
# "coordinator" also share the with-data stage.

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
CMD ["python", "-m", "split_learning.server"]


# The clients train on the data, the coordinator shares it out and tests on it
FROM base AS with-data
RUN pip install --no-cache-dir torchvision==0.28.0 --index-url https://download.pytorch.org/whl/cpu
COPY model/ model/
COPY split_learning/ split_learning/
COPY dataset/ dataset/


FROM with-data AS client
CMD ["python", "-m", "split_learning.client"]


# Only the coordinator reads config.toml; docker-compose.yml mounts it over this copy
FROM with-data AS coordinator
COPY config.toml ./
CMD ["python", "-m", "split_learning.coordinator"]
