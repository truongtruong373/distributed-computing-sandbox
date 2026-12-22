"""Settings of the split learning server and its clients.

The broker settings below are used by all three processes. The training
settings are read from config.toml only by the server, which sends them to the
clients.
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

# config.toml in the project root, or the file named by the environment variable CONFIG_FILE
CONFIG_FILE = Path(os.getenv("CONFIG_FILE")
                   or Path(__file__).resolve().parents[1] / "config.toml")


def load_settings(path=CONFIG_FILE):
    """Returns the [train] table: lr, momentum, batch_size, steps and cut."""
    with open(path, "rb") as file:
        train = tomllib.load(file)["train"]
    return {key: train[key] for key in ("lr", "momentum", "batch_size", "steps", "cut")}
