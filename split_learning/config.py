"""Settings of the split learning client and server.

The training settings are read from config.toml in the project root, or from the
file named by the environment variable CONFIG_FILE. The client and the server
must use the same ones. The broker settings are below.
"""

import os
import tomllib
from pathlib import Path
from urllib.parse import quote

# RabbitMQ login and address
RABBITMQ_USER = "admin"
RABBITMQ_PASSWORD = "admin"
RABBITMQ_HOST = "localhost"
RABBITMQ_PORT = 5672

# The environment variable RABBITMQ_URL, if set, replaces the four values above
RABBITMQ_URL = os.getenv("RABBITMQ_URL") or (
    f"amqp://{quote(RABBITMQ_USER, safe='')}:{quote(RABBITMQ_PASSWORD, safe='')}"
    f"@{RABBITMQ_HOST}:{RABBITMQ_PORT}/%2F")

# Training settings
CONFIG_FILE = Path(os.getenv("CONFIG_FILE")
                   or Path(__file__).resolve().parents[1] / "config.toml")
with open(CONFIG_FILE, "rb") as file:
    _train = tomllib.load(file)["train"]

LR = _train["lr"]
MOMENTUM = _train["momentum"]
BATCH_SIZE = _train["batch_size"]
STEPS = _train["steps"]
CUT = _train["cut"]
