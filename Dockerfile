# Images of the split learning server and its two clients, built by
# docker-compose.yml. All three stages start from the base stage; "head" and
# "server" also share the with-data stage.

FROM python:3.14-slim AS base
WORKDIR /app
ENV PYTHONUNBUFFERED=1

# CPU build of PyTorch: much smaller than the default one with CUDA
RUN pip install --no-cache-dir torch==2.13.0 --index-url https://download.pytorch.org/whl/cpu
RUN pip install --no-cache-dir numpy==2.3.5 pika==1.4.1

# tc, used by docker-compose.limits.yml to limit the bandwidth
RUN apt-get update && apt-get install -y --no-install-recommends iproute2 \
    && rm -rf /var/lib/apt/lists/*


# Client tail has no data, so it needs neither torchvision nor dataset/
FROM base AS tail
COPY model/ model/
COPY split_learning/ split_learning/
CMD ["python", "-m", "split_learning.client_tail"]


# Client head trains on the data, the server tests on it
FROM base AS with-data
RUN pip install --no-cache-dir torchvision==0.28.0 --index-url https://download.pytorch.org/whl/cpu
COPY model/ model/
COPY split_learning/ split_learning/
COPY dataset/ dataset/


FROM with-data AS head
CMD ["python", "-m", "split_learning.client_head"]


# Only the server reads config.toml; docker-compose.yml mounts it over this copy
FROM with-data AS server
COPY config.toml ./
CMD ["python", "-m", "split_learning.server"]
